"""Capture only annual differentiable work; keep monthly GRU and AdamW eager."""
import numpy as np
import torch


def annual_prediction(model, annual, initial_z, base, initial_age, arm):
    b, years, _ = annual.shape
    h = torch.tanh(model.initial(torch.cat([
        initial_z, torch.log1p(initial_age)[:, None] / np.log(501.)], -1)))
    outputs = []
    for year in range(years):
        age = ((initial_age + year) / 500.)[:, None]
        fraction = torch.full_like(age, (year + 1.) / 40.)
        inputs = torch.cat([annual[:, year], initial_z, age, fraction, torch.zeros_like(base)], -1)
        h = model.annual(inputs, h)
        estimate = model.head(h).float()
        outputs.append(base.float() + estimate if arm == 'anchored' else estimate)
    return torch.stack(outputs, 1)


class CapturedAnnualStep:
    def __init__(self, model, optimizer, inputs, truth, arm, pool=None):
        from carbonglobe.v2 import matched_loss
        self.model, self.optimizer, self.arm = model, optimizer, arm
        self.batch_size = len(truth)
        self.annual_parameters = [*model.initial.parameters(), *model.annual.parameters(), *model.head.parameters()]
        climate, initial, base, age = inputs
        self.initial, self.base, self.age, self.truth = initial.clone(), base.clone(), age.clone(), truth.clone()
        self.annual = torch.empty((len(truth), truth.shape[1], 128), dtype=torch.float32, device=climate.device, requires_grad=True)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            encoded, _ = model.monthly(climate.reshape(len(truth)*truth.shape[1],12,136))
            self.annual.copy_(encoded[:,-1].reshape_as(self.annual))
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                for p in self.annual_parameters:p.grad=None
                self.annual.grad=None
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    p=annual_prediction(model,self.annual,self.initial,self.base,self.age,arm)
                    loss=matched_loss(p,self.truth,.5)
                loss.backward()
        del p,loss
        torch.cuda.current_stream().wait_stream(self.stream)
        for p in self.annual_parameters:p.grad=None
        self.annual.grad=None
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=self.stream,pool=pool):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                self.prediction=annual_prediction(model,self.annual,self.initial,self.base,self.age,arm)
                self.loss=matched_loss(self.prediction,self.truth,.5)
            self.loss.backward()
        torch.cuda.current_stream().wait_stream(self.stream)
        self.gradients=[p.grad for p in self.annual_parameters]
        self.annual_gradient=self.annual.grad

    def run(self,inputs,truth):
        from sync_optimization import step
        if len(truth)!=self.batch_size:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                _,p,loss,norm=step(self.model,self.optimizer,inputs,truth,self.arm,0.,False)
            torch.cuda.current_stream().wait_stream(self.stream)
            return p,loss,norm
        self.optimizer.zero_grad(set_to_none=True)
        climate,initial,base,age=inputs
        with torch.autocast('cuda',dtype=torch.bfloat16):
            encoded,_=self.model.monthly(climate.reshape(len(truth)*truth.shape[1],12,136))
            annual=encoded[:,-1].reshape(len(truth),truth.shape[1],128)
        with torch.no_grad():self.annual.copy_(annual)
        self.initial.copy_(initial);self.base.copy_(base);self.age.copy_(age);self.truth.copy_(truth)
        for p,g in zip(self.annual_parameters,self.gradients):p.grad=g
        self.annual.grad=self.annual_gradient
        self.graph.replay()
        annual.backward(self.annual_gradient)
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
        if not (torch.isfinite(self.loss.detach())&torch.isfinite(norm)).item():
            raise ValueError('Nonfinite annual-graph loss/gradient')
        self.optimizer.step()
        return self.prediction.detach(),self.loss.detach(),norm.detach()


class AnnualGraphManager:
    def __init__(self,models,optimizers,batch_size):
        self.models,self.optimizers,self.batch_size=models,optimizers,batch_size
        self.captures={}

    def run(self,arm,inputs,truth):
        from sync_optimization import step
        if len(truth)!=self.batch_size and arm not in self.captures:
            _,p,loss,norm=step(self.models[arm],self.optimizers[arm],inputs,truth,arm,0.,False)
            return p,loss,norm
        if arm not in self.captures:
            pool=next(iter(self.captures.values())).graph.pool() if self.captures else None
            self.captures[arm]=CapturedAnnualStep(self.models[arm],self.optimizers[arm],inputs,truth,arm,pool)
        return self.captures[arm].run(inputs,truth)


def build_graph_worker(module, generated_path):
    from pathlib import Path
    import hashlib
    from sync_optimization import build_worker
    path=Path(generated_path)
    sync_path=path.with_name('generated_sync_worker.py')
    worker,_=build_worker(module,sync_path)
    source=sync_path.read_text(encoding='utf-8')
    old="    torch.cuda.reset_peak_memory_stats()\n"
    new=old+"    if not cfg['amp_bfloat16'] or cfg['endpoint_loss_weight'] != .5:\n        raise ValueError('Annual graph runtime requires the validated AMP and loss settings')\n    graph_steps = AnnualGraphManager(models, optimizers, cfg['batch_size'])\n"
    if source.count(old)!=1:raise RuntimeError('Training memory-reset marker differs')
    source=source.replace(old,new)
    old='''                        optimizers[arm].zero_grad(set_to_none=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["amp_bfloat16"]):
                            p = model(climate, block["initial"][rows], block["base"][rows], block["age"][rows], arm)
                            loss = matched_loss(p, block["truth"][rows], cfg["endpoint_loss_weight"])
                        loss.backward()
                        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                        if not (torch.isfinite(loss.detach()) & torch.isfinite(norm)).item():
                            raise ValueError("Nonfinite loss or gradient")
                        optimizers[arm].step()
'''
    new='''                        p, loss, norm = graph_steps.run(arm, (climate, block["initial"][rows], block["base"][rows], block["age"][rows]), block["truth"][rows])
'''
    if source.count(old)!=1:raise RuntimeError('Training step template differs')
    source=source.replace(old,new)
    path.write_text(source,encoding='utf-8')
    namespace=dict(worker.__globals__)
    namespace['AnnualGraphManager']=AnnualGraphManager
    exec(compile(source,str(path),'exec'),namespace)
    return namespace['worker'],hashlib.sha256(path.read_bytes()).hexdigest()
