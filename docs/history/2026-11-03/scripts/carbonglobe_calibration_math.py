"""Convex calibration under an explicit score/moment sensitivity box."""
import itertools
import numpy as np
from scipy.optimize import minimize


def fit_gradient(scores,gram,points):
    curvature=np.einsum('ki,ij,kj->k',points,gram,points)
    return np.linalg.solve(2*points,scores[1:]-scores[0]-curvature)


def objective(x,s0,g,q):
    return float(s0+2*np.dot(g,x)+x@q@x)


def robust_calibration(scores,gram,points,monotone_matrix,score_halfwidth=.0005,
                       diagonal_relative=.10,cross_correlation=.03):
    n=len(gram);assert points.shape==(n,n) and np.linalg.matrix_rank(points)==n
    pairs=[(0,5),(1,5),(2,4),(3,4)]
    inv=np.linalg.inv(points);g=fit_gradient(scores,gram,points)
    nominal=-np.linalg.solve(gram,g)
    assert np.linalg.eigvalsh(gram).min()>0
    # After normalizing by sqrt(diag(Q)), every admissible matrix has diagonal
    # >=.9 and at most two off-diagonal entries of magnitude .03 per row.
    # Gershgorin therefore makes every Q in this box positive definite.
    assert 1-diagonal_relative-2*cross_correlation>0
    def oracle(x):
        v=inv.T@x;weights=np.r_[1-v.sum(),v]
        c=np.outer(x,x)-np.einsum('k,ki,kj->ij',v,points,points)
        sw=scores+score_halfwidth*np.sign(weights)
        qw=gram.copy();qw[np.diag_indices(n)]+=diagonal_relative*np.diag(gram)*np.sign(np.diag(c))
        for i,j in pairs:
            extra=cross_correlation*np.sqrt(gram[i,i]*gram[j,j])*np.sign(c[i,j])
            qw[i,j]+=extra;qw[j,i]+=extra
        assert np.linalg.eigvalsh(qw).min()>0
        gw=fit_gradient(sw,qw,points)
        value=objective(x,sw[0],gw,qw)
        explicit=objective(x,scores[0],g,gram)+score_halfwidth*np.abs(weights).sum()
        explicit+=diagonal_relative*np.sum(np.diag(gram)*np.abs(np.diag(c)))
        explicit+=2*cross_correlation*sum(np.sqrt(gram[i,i]*gram[j,j])*abs(c[i,j]) for i,j in pairs)
        np.testing.assert_allclose(value,explicit,atol=1e-11,rtol=1e-11)
        return value,(float(sw[0]),gw,qw)
    worlds=[(float(scores[0]),g,gram)]
    x=nominal if np.min(1+monotone_matrix@nominal)>1e-6 else np.zeros(n)
    worlds.append(oracle(x)[1]);worlds.append(oracle(np.zeros(n))[1])
    history=[]
    for iteration in range(80):
        ss=np.array([w[0] for w in worlds]);gg=np.stack([w[1] for w in worlds]);qq=np.stack([w[2] for w in worlds])
        def values(z):return ss+2*gg@z+np.einsum('i,kij,j->k',z,qq,z)
        def constraint(z):return z[-1]-values(z[:-1])
        def jac(z):return np.column_stack([-2*(gg+np.einsum('kij,j->ki',qq,z[:-1])),np.ones(len(worlds))])
        z0=np.r_[x,float(values(x).max())+1e-10]
        opt=minimize(lambda z:float(z[-1]),z0,jac=lambda z:np.r_[np.zeros(n),1.],method='SLSQP',
          constraints=[{'type':'ineq','fun':constraint,'jac':jac},
                       {'type':'ineq','fun':lambda z:1+monotone_matrix@z[:-1]-1e-6,
                        'jac':lambda z:np.column_stack([monotone_matrix,np.zeros(len(monotone_matrix))])}],
          options={'ftol':1e-12,'maxiter':500})
        assert opt.success,opt.message
        x=opt.x[:-1];worst,world=oracle(x);gap=worst-float(opt.x[-1])
        history.append({'iteration':iteration,'active_worlds':len(worlds),'oracle_gap':float(gap),
                        'epigraph':float(opt.x[-1]),'worst_sensitivity_MSE':worst})
        assert np.min(1+monotone_matrix@x)>=1e-6-1e-9
        if gap<=2e-10:break
        worlds.append(world)
    else:raise AssertionError('Sensitivity-box cutting plane did not converge')
    return {'nominal_gradient':g.tolist(),'nominal_optimum':nominal.tolist(),
            'nominal_optimum_MSE':objective(nominal,scores[0],g,gram),
            'nominal_optimum_monotone':bool(np.min(1+monotone_matrix@nominal)>0),
            'robust_coefficients':x.tolist(),'robust_nominal_MSE':objective(x,scores[0],g,gram),
            'robust_worst_box_MSE':oracle(x)[0],'history':history,
            'score_halfwidth_assumed':score_halfwidth,'diagonal_relative_box':diagonal_relative,
            'cross_correlation_box':cross_correlation,
            'bounds_are_sensitivity_assumptions_not_confidence_intervals':True,
            'actual_public_score_estimate':None}


def independent_check():
    rng=np.random.default_rng(20261103);b=rng.uniform(.5,3.,size=(40,2));basis=np.zeros((6,40,2))
    for k,(lo,hi,f) in enumerate([(0,20,0),(20,40,0),(0,20,1),(20,40,1)]):basis[k,lo:hi,f]=b[lo:hi,f]
    for index,f in [(4,1),(5,0)]:
        for lo,hi in [(0,20),(20,40)]:
            a=b[lo:hi,f];s=a/(a+1);mu=np.sum(a*a*s)/np.sum(a*a)
            basis[index,lo:hi,f]=a*(s-mu)
    q=basis.reshape(6,-1)@basis.reshape(6,-1).T/b.size
    qh=q[0,0]/q[1,1];qa=q[2,2]/q[3,3]
    z=np.array([[.06,.06,0,0,0,0],[0,0,-.05,-.05,0,0],
      [0,0,-.05,.05*qa,0,0],[.07,-.07*qh,-.05,.05*qa,0,0],
      [0,0,-.05,.05*qa,-.7,0],[0,0,-.05,.05*qa,-.7,-1.2]])
    truth_coeff=np.array([-.02,.03,.01,-.04,-.2,-.3])
    noise=rng.normal(scale=.01,size=b.shape)
    projection=np.linalg.solve(q,np.einsum('kij,ij->k',basis,noise)/b.size)
    noise-=np.einsum('k,kij->ij',projection,basis)
    truth=b+np.einsum('k,kij->ij',truth_coeff,basis)+noise
    assert truth.min()>0
    scores=np.array([np.mean((b-truth)**2)]+[np.mean((b+np.einsum('k,kij->ij',v,basis)-truth)**2) for v in z])
    fitted=-np.linalg.solve(q,fit_gradient(scores,q,z))
    np.testing.assert_allclose(fitted,truth_coeff,atol=1e-10,rtol=1e-9)
    np.testing.assert_allclose(objective(fitted,scores[0],fit_gradient(scores,q,z),q),np.mean(noise**2),atol=1e-13)
    return {'independent_synthetic_six_direction_reconstruction_passed':True,
            'known_coefficients_recovered':fitted.tolist(),'hidden_labels_used':False}
