"""One-block CPU prefetch, preserving the original site and minibatch order."""
from concurrent.futures import ThreadPoolExecutor

from .fullcg_data import site_blocks
from .profile_gru import make_block


def prefetch_one(items, loader):
    """Only one next item can be queued; loader exceptions reach the caller."""
    iterator = iter(items)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='v3_readonly_reader')
    pending = None
    try:
        first = next(iterator, None)
        if first is None:
            return
        pending = executor.submit(loader, first)
        while pending is not None:
            value = pending.result()
            item = next(iterator, None)
            pending = executor.submit(loader, item) if item is not None else None
            yield value
            del value
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def cpu_block(data, positions, stats, years, pin_memory):
    block = make_block(data, positions, stats, 0, years, device='cpu')
    return {key: value.pin_memory() for key, value in block.items()} if pin_memory else block


def to_cuda(block, non_blocking):
    return {key: value.to('cuda', non_blocking=non_blocking) for key, value in block.items()}


def training_blocks(data, stats, cfg, seed, epoch, years, first_block=0):
    scheduled = ((bi, positions) for bi, positions in
                 enumerate(site_blocks(len(data['ids']), cfg['training_site_block'], seed, epoch))
                 if bi >= first_block)
    if not cfg.get('cpu_prefetch', False):
        for bi, positions in scheduled:
            yield bi, positions, make_block(data, positions, stats, 0, years)
        return
    pin = cfg.get('pin_memory', True)

    def load(item):
        bi, positions = item
        return bi, positions, cpu_block(data, positions, stats, years, pin)

    for bi, positions, host in prefetch_one(scheduled, load):
        device = to_cuda(host, non_blocking=pin)
        yield bi, positions, device
        del device, host
