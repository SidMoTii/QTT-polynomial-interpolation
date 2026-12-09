import torch as tn
import torchtt as tntt
from .utils import *

def d_coeff_mat(M, order=0):
    if order == 0:
        return M
    elif order == 1:
        return M[:, 1:] * tn.tensor([1, 2, 3], dtype=M.dtype)
    elif order == 2:
        return M[:, 2:] * tn.tensor([2, 6], dtype=M.dtype)
    else:
        raise ValueError("Only derivative orders 0, 1, and 2 are supported.")
    

def qtt_skcubic2d(mps, fscale,f_boundary, eps = 1e-15, order = 1, p_derivative = [0,0],boundary = 'lineare'):

    if not isinstance(f_boundary, list):
        f_boundary = [f_boundary, None]

    ni = len(mps.N)//2
    nc = fscale - ni 

    id0 = I_qtt(ni)
    ones = tntt.ones([2,2]*ni)
    onesf = tntt.ones([2]*nc)

    id0 = I_qtt(ni)
    sm10 = R_qtt( 2**ni -1, ni)
    sm20 = R_qtt( 2**ni -2, ni)
    smm10 = L_qtt( 1, ni)
    ones = tntt.ones([1]*ni)
    onesf = tntt.ones([2]*nc)
    delta = dmps(2**ni -1,ni)
    deltae = tntt.kron(delta,onesf)

    if order == 1:
        # Build Kernel interpolant
        Mkc = tn.tensor([
            [0, 2, 0, 0],
            [-1, 0, 1, 0],
            [2, -5, 4, -1],
            [-1, 3, -3, 1]
        ], dtype=tn.float64) /2

        Mkct = Mkc.t()

        Om10 = smm10 + 3*dmpo(0,0,ni) - 3*dmpo(0,1,ni) + dmpo(0,2,ni) 
        O20 = sm20 - 3*dmpo(2**ni-1,2**ni-1,ni) + dmpo(2**ni-1,2**ni-2,ni)
        delta2 = dmps(2**ni -2,ni) + 3*dmps(2**ni -1,ni)
        delta2e = tntt.kron(delta2,onesf)
    elif order == 2:

        Mkct = tn.tensor([
            [1, -3, 3, -1],
            [4, 0, -6, 3],
            [1, 3, 3, -3],
            [0,0, 0, 1]
        ], dtype=tn.float64) /6

        Om10 = smm10 + 3*dmpo(0,0,ni) - 3*dmpo(0,1,ni) + dmpo(0,2,ni) 
        O20 = sm20 - 3*dmpo(2**ni-1,2**ni-1,ni) + dmpo(2**ni-1,2**ni-2,ni)
        delta2 = dmps(2**ni -2,ni) + 3*dmps(2**ni -1,ni)
        delta2e = tntt.kron(delta2,onesf)
    
        if boundary == 'quadratic':
            # Keep the quadratic ghost extrapolation initialized above.
            pass
        elif boundary == 'lineare':
            Om10 = smm10 + 2*dmpo(0,0,ni) - dmpo(0,1,ni) 
            O20 = sm20 - dmpo(2**ni-1,2**ni-1,ni) 
            delta2 = dmps(2**ni -2,ni) + 2*dmps(2**ni -1,ni)
        elif boundary == 'mirror':
            Om10 = smm10 +  dmpo(0,1,ni) 
            O20 = sm20 + dmpo(2**ni-1,2**ni-1,ni) 
            delta2 = dmps(2**ni -2,ni) 
        elif boundary == 'clamped':
            Om10 = smm10 +  dmpo(0,0,ni) 
            O20 = sm20 
            delta2 = dmps(2**ni -2,ni) + dmps(2**ni -1,ni)

    if type(f_boundary[0]) is str:
        if f_boundary[0] == 'gaussian':
            scale = ni
            base_scaling = 2.0 ** (-4.0 / 3.0)
            r = 10
            f11 = 1 + (base_scaling**scale) * np.random.randn()
            bx = (1 + (base_scaling**scale)  * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]) ) * (1-delta) + f11*delta
            by = (1 + (base_scaling**scale) * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1])) * (1-delta) + f11*delta
            corner = f11*delta
            corner2 = f11*delta2
        
        elif f_boundary[0] == 'zero':
            f11 = 0
            bx = tntt.zeros([2]*ni)
            by = tntt.zeros([2]*ni)
            corner = f11*delta
            corner2 = f11*delta2

    else:
        f11 = f_boundary[-1]
        bx = f_boundary[0]
        by = f_boundary[1]
        corner = f11*delta
        corner2 = f11*delta2

    mbx = zukron( delta , bx )
    mbx2 = zukron( delta2 , bx )
    

    Mx = d_coeff_mat(Mkct, p_derivative[0]) 
    My = d_coeff_mat(Mkct, p_derivative[1])
    pols = [tntt.TT(qtt_polynomial_cores(Mx[i], nc)) for i in range(4)]
    polsx = [tntt.kron( ones, zukron(tntt.TT(qtt_polynomial_cores(Mx[i], nc)) , onesf) ).round(eps) for i in range(4)]
    polsy = [tntt.kron( ones, zukron( onesf , tntt.TT( qtt_polynomial_cores(My[i], nc)) )).round(eps) for i in range(4)]

    zones = zukron(onesf, onesf)
    mps = tntt.kron(mps, zones )
    mbx = tntt.kron(mbx, zones )
    mbx2 = tntt.kron(mbx2,zones )

    oneso = tntt.eye([2]*nc)
    id = tntt.kron(id0,oneso)
    sm1 = tntt.kron(sm10,oneso)
    Om1 = tntt.kron(Om10,oneso)
    O2 = tntt.kron(O20,oneso)


    f_kx =  (zukron(Om1,id) @ mps) *( polsx[0] ) + ( mps *  polsx[1] ) + ( zukron(sm1,id) @ mps + mbx) * (polsx[2]) +  ( zukron(O2,id) @ mps + mbx2) * ( polsx[3])
    f_kx = f_kx.round(eps)

    By = tntt.kron( ( Om10 @ by) , pols[0] ) + tntt.kron( by , pols[1] ) +  tntt.kron( sm10 @ by + corner, pols[2]) +  tntt.kron( O20 @ by + corner2 ,  pols[3])
    By = By.round(eps)
    mby = zukron( By , deltae )
    mby2 = zukron( By , delta2e )
    
    f_kcs = (zukron(id,Om1) @ f_kx) * ( polsy[0] ) + ( f_kx * polsy[1] ) + ( zukron(id,sm1) @ f_kx + mby) * (polsy[2]) + ( zukron(id,O2) @ f_kx + mby2) * (polsy[3]) 
    f_kcs = f_kcs.round(eps)

    return f_kcs


def qtt_skcubic2d_p(mps, fscale, eps = 1e-15, order = 1, p_derivative = [0,0]):


    ni = len(mps.N)//2
    nc = fscale - ni 

    id0 = I_qtt(ni)
    ones = tntt.ones([2,2]*ni)
    onesf = tntt.ones([2]*nc)

    if order == 1:
        # Build Kernel interpolant
        Mkc = tn.tensor([
            [0, 2, 0, 0],
            [-1, 0, 1, 0],
            [2, -5, 4, -1],
            [-1, 3, -3, 1]
        ], dtype=tn.float64) /2
        Mkct = Mkc.t()

    elif order == 2:
        Mkct = tn.tensor([
            [1, -3, 3, -1],
            [4, 0, -6, 3],
            [1, 3, 3, -3],
            [0,0, 0, 1]
        ], dtype=tn.float64) /6

    sm10 = P_qtt( 2**ni -1, ni)
    O20 = P_qtt( 2**ni -2, ni)
    Om10 = P_qtt( 1, ni)


    Mx = d_coeff_mat(Mkct, p_derivative[0]) 
    My = d_coeff_mat(Mkct, p_derivative[1])
    polsx = [tntt.kron( ones, zukron(tntt.TT(qtt_polynomial_cores(Mx[i], nc)) , onesf) ).round(eps) for i in range(4)]
    polsy = [tntt.kron( ones, zukron( onesf , tntt.TT( qtt_polynomial_cores(My[i], nc)) )).round(eps) for i in range(4)]

    
    zones2 = zukron(onesf, onesf)

    oneso = tntt.eye([2]*nc)
    id = tntt.kron(id0,oneso)
    sm1 = tntt.kron(sm10,oneso)
    Om1 = tntt.kron(Om10,oneso)
    O2 = tntt.kron(O20,oneso)

    mps = tntt.kron(mps, zones2 )
    #interpolate y,
    f_ky = (zukron(id,Om1) @ mps) * ( polsy[0] ) + ( mps * polsy[1] ) + ( zukron(id,sm1) @ mps ) * (polsy[2]) + ( zukron(id,O2) @ mps ) * (polsy[3]) 
    f_ky = f_ky.round(eps)

    #interpolate x
    f_kxy =  (zukron(Om1,id) @ f_ky) *( polsx[0] ) + ( f_ky *  polsx[1] ) + ( zukron(sm1,id) @ f_ky ) * (polsx[2]) +  ( zukron(O2,id) @ f_ky ) * ( polsx[3])
    f_kxy = f_kxy.round(eps)

    return f_kxy

def qtt_skcubic3d_p(mps, fscale, eps = 1e-15, order = 1, p_derivative = [0,0,0]):


    ni = len(mps.N)//3
    nc = fscale - ni 

    id0 = I_qtt(ni)
    ones = tntt.ones([2,2,2]*ni)
    onesf = tntt.ones([2]*nc)

    if order == 1:
        # Build Kernel interpolant
        Mkc = tn.tensor([
            [0, 2, 0, 0],
            [-1, 0, 1, 0],
            [2, -5, 4, -1],
            [-1, 3, -3, 1]
        ], dtype=tn.float64) /2
        Mkct = Mkc.t()

    elif order == 2:
        Mkct = tn.tensor([
            [1, -3, 3, -1],
            [4, 0, -6, 3],
            [1, 3, 3, -3],
            [0,0, 0, 1]
        ], dtype=tn.float64) /6

    sm10 = P_qtt( 2**ni -1, ni)
    O20 = P_qtt( 2**ni -2, ni)
    Om10 = P_qtt( 1, ni)


    Mx = d_coeff_mat(Mkct, p_derivative[0]) 
    My = d_coeff_mat(Mkct, p_derivative[1])
    Mz = d_coeff_mat(Mkct, p_derivative[2])
    polsx = [tntt.kron( ones, zukron3(tntt.TT(qtt_polynomial_cores(Mx[i], nc)) , onesf,onesf) ).round(eps) for i in range(4)]
    polsy = [tntt.kron( ones, zukron3( onesf , tntt.TT( qtt_polynomial_cores(My[i], nc)), onesf )).round(eps) for i in range(4)]
    polsz = [tntt.kron( ones, zukron3( onesf , onesf , tntt.TT( qtt_polynomial_cores(Mz[i], nc)) )).round(eps) for i in range(4)]
    
    zones3 = zukron3(onesf, onesf, onesf)

    oneso = tntt.eye([2]*nc)
    id = tntt.kron(id0,oneso)
    sm1 = tntt.kron(sm10,oneso)
    Om1 = tntt.kron(Om10,oneso)
    O2 = tntt.kron(O20,oneso)

    mps = tntt.kron(mps, zones3 )
    #interpolate y,
    f_ky = (zukron3(id,Om1,id) @ mps) * ( polsy[0] ) + ( mps * polsy[1] ) + ( zukron3(id,sm1,id) @ mps ) * (polsy[2]) + ( zukron3(id,O2,id) @ mps ) * (polsy[3]) 
    f_ky = f_ky.round(eps)

    #interpolate x
    f_kxy =  (zukron3(Om1,id,id) @ f_ky) *( polsx[0] ) + ( f_ky *  polsx[1] ) + ( zukron3(sm1,id,id) @ f_ky ) * (polsx[2]) +  ( zukron3(O2,id,id) @ f_ky ) * ( polsx[3])
    f_kxy = f_kxy.round(eps)

    #interpolate z
    f_kcs = (zukron3(id,id,Om1) @ f_kxy) * ( polsz[0] ) + ( f_kxy * polsz[1] ) + ( zukron3(id,id,sm1) @ f_kxy ) * (polsz[2]) + ( zukron3(id,id,O2) @ f_kxy ) * (polsz[3]) 
    f_kcs = f_kcs.round(eps)

    return f_kcs

def skcubic_i(mps, fscale, f_boundary, eps = 1e-15,epsilon = 0.1 , order = 1, boundary = 'lineare'):

    if not isinstance(f_boundary, tuple):
        f_boundary = [f_boundary, None]

    ni = len(mps.N)
    nc = fscale - ni 

    id0 = I_qtt(ni)
    sm10 = R_qtt( 2**ni -1, ni)
    sm20 = R_qtt( 2**ni -2, ni)
    smm10 = L_qtt( 1, ni)
    ones = tntt.ones([8]*ni)
    onesf = tntt.ones([2]*nc)
    delta = dmps(2**ni -1,ni)
    deltae = tntt.kron(delta,onesf)

    if order == 1:
        # Build Kernel interpolant
        Mkc = tn.tensor([
            [0, 2, 0, 0],
            [-1, 0, 1, 0],
            [2, -5, 4, -1],
            [-1, 3, -3, 1]
        ], dtype=tn.float64) /2

        Mkct = Mkc.t()

        Om10 = smm10 + 3*dmpo(0,0,ni) - 3*dmpo(0,1,ni) + dmpo(0,2,ni) 
        O20 = sm20 - 3*dmpo(2**ni-1,2**ni-1,ni) + dmpo(2**ni-1,2**ni-2,ni)
        delta2 = dmps(2**ni -2,ni) + 3*dmps(2**ni -1,ni)
        delta2e = tntt.kron(delta2,onesf)
    elif order == 2:

        Mkct = tn.tensor([
            [1, -3, 3, -1],
            [4, 0, -6, 3],
            [1, 3, 3, -3],
            [0,0, 0, 1]
        ], dtype=tn.float64) /6

        Om10 = smm10 + 3*dmpo(0,0,ni) - 3*dmpo(0,1,ni) + dmpo(0,2,ni) 
        O20 = sm20 - 3*dmpo(2**ni-1,2**ni-1,ni) + dmpo(2**ni-1,2**ni-2,ni)
        delta2 = dmps(2**ni -2,ni) + 3*dmps(2**ni -1,ni)
        delta2e = tntt.kron(delta2,onesf)
    
        if boundary == 'lineare':
            Om10 = smm10 + 2*dmpo(0,0,ni) - dmpo(0,1,ni) 
            O20 = sm20 - dmpo(2**ni-1,2**ni-1,ni) 
            delta2 = dmps(2**ni -2,ni) + 2*dmps(2**ni -1,ni)
        elif boundary == 'mirror':
            Om10 = smm10 +  dmpo(0,1,ni) 
            O20 = sm20 + dmpo(2**ni-1,2**ni-1,ni) 
            delta2 = dmps(2**ni -2,ni) 
        elif boundary == 'clamped':
            Om10 = smm10 +  dmpo(0,0,ni) 
            O20 = sm20 
            delta2 = dmps(2**ni -2,ni) + dmps(2**ni -1,ni)

    if type(f_boundary[0]) is str:
        if f_boundary[0] == 'gaussian':
            scale = ni
            base_scaling = 2.0 ** (-4.0 / 3.0)
            r = 10
            f11 = 1 + (base_scaling**scale) * epsilon * np.random.randn()
            bx = (1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]) ) * (1-delta) + f11*delta
            by = (1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1])) * (1-delta) + f11*delta
            corner = f11*delta
            corner2 = f11*delta2
        
        elif f_boundary[0] == 'zero':
            f11 = 0
            bx = tntt.zeros([2]*ni)
            by = tntt.zeros([2]*ni)
            corner = f11*delta
            corner2 = f11*delta2

    else:
        f11 = f_boundary[0][-1]
        bx = tntt.TT(tn.tensor(f_boundary[0],dtype=tn.float64),[2]*ni,eps=eps)
        by = tntt.TT( tn.tensor(f_boundary[1],dtype=tn.float64),[2]*ni,eps=eps)
        corner = f11*delta
        corner2 = f11*delta2

    mbx = zkron( delta , bx )
    mbx2 = zkron( delta2 , bx )

    pols = [tntt.TT(qtt_polynomial_cores(Mkct[i], nc)) for i in range(4)]
    polsx = [tntt.kron( ones, zkron(tntt.TT(qtt_polynomial_cores(Mkct[i], nc)) , onesf) ).round(eps) for i in range(4)]
    polsy = [tntt.kron( ones, zkron( onesf , tntt.TT( qtt_polynomial_cores(Mkct[i], nc)) ) ).round(eps) for i in range(4)]
    
    zones = zkron(onesf, onesf)
    mps = tntt.kron(mps, zones )
    mbx = tntt.kron(mbx, zones )
    mbx2 = tntt.kron(mbx2,zones )

    oneso = tntt.eye([2]*nc)
    id = tntt.kron(id0,oneso)
    sm1 = tntt.kron(sm10,oneso)
    Om1 = tntt.kron(Om10,oneso)
    O2 = tntt.kron(O20,oneso)

    f_kx =  (zkron(Om1,id) @ mps) *( polsx[0] ) + ( mps *  polsx[1] ) + ( zkron(sm1,id) @ mps + mbx) * (polsx[2]) +  ( zkron(O2,id) @ mps + mbx2) * ( polsx[3])
    f_kx = f_kx.round(eps)

    By = tntt.kron( ( Om10 @ by) , pols[0] ) + tntt.kron( by , pols[1] ) +  tntt.kron( sm10 @ by + corner, pols[2]) +  tntt.kron( O20 @ by + corner2 ,  pols[3])
    By = By.round(eps)
    mby = zkron( By , deltae )
    mby2 = zkron( By , delta2e )
    
    f_kcs = (zkron(id,Om1) @ f_kx) * ( polsy[0] ) + ( f_kx * polsy[1] ) + ( zkron(id,sm1) @ f_kx + mby) * (polsy[2]) + ( zkron(id,O2) @ f_kx + mby2) * (polsy[3]) 
    f_kcs = f_kcs.round(eps)

    return f_kcs



def qtt_skcubic3d_p(mps, fscale, eps = 1e-15,epsilon = 0.1, order = 1, p_derivative = [0,0,0]):


    ni = len(mps.N)//3
    nc = fscale - ni 

    id0 = I_qtt(ni)
    ones = tntt.ones([2]*ni)
    onesf = tntt.ones([2]*nc)

    if order == 1:
        # Build Kernel interpolant
        Mkc = tn.tensor([
            [0, 2, 0, 0],
            [-1, 0, 1, 0],
            [2, -5, 4, -1],
            [-1, 3, -3, 1]
        ], dtype=tn.float64) /2
        Mkct = Mkc.t()

    elif order == 2:
        Mkct = tn.tensor([
            [1, -3, 3, -1],
            [4, 0, -6, 3],
            [1, 3, 3, -3],
            [0,0, 0, 1]
        ], dtype=tn.float64) /6

    sm10 = P_qtt( 2**ni -1, ni)
    O20 = P_qtt( 2**ni -2, ni)
    Om10 = P_qtt( 1, ni)


    Mx = d_coeff_mat(Mkct, p_derivative[0]) 
    My = d_coeff_mat(Mkct, p_derivative[1])
    Mz = d_coeff_mat(Mkct, p_derivative[2])
    polsx = [tntt.kron( ones, zukron3(tntt.TT(qtt_polynomial_cores(Mx[i], nc)) , onesf,onesf) ).round(eps) for i in range(4)]
    polsy = [tntt.kron( ones, zukron3( onesf , tntt.TT( qtt_polynomial_cores(My[i], nc)), onesf )).round(eps) for i in range(4)]
    polsz = [tntt.kron( ones, zukron3( onesf , onesf , tntt.TT( qtt_polynomial_cores(Mz[i], nc)) )).round(eps) for i in range(4)]
    
    zones3 = zukron3(onesf, onesf, onesf)

    oneso = tntt.eye([2]*nc)
    id = tntt.kron(id0,oneso)
    sm1 = tntt.kron(sm10,oneso)
    Om1 = tntt.kron(Om10,oneso)
    O2 = tntt.kron(O20,oneso)

    mps = tntt.kron(mps, zones3 )
    #interpolate y,
    f_ky = (zukron3(id,Om1,id) @ mps) * ( polsy[0] ) + ( mps * polsy[1] ) + ( zukron3(id,sm1,id) @ mps ) * (polsy[2]) + ( zukron3(id,O2,id) @ mps ) * (polsy[3]) 
    f_ky = f_ky.round(eps)

    #interpolate x
    f_kxy =  (zukron3(Om1,id,id) @ f_ky) *( polsx[0] ) + ( f_ky *  polsx[1] ) + ( zukron3(sm1,id,id) @ f_ky ) * (polsx[2]) +  ( zukron3(O2,id,id) @ f_ky ) * ( polsx[3])
    f_kxy = f_kxy.round(eps)

    #interpolate z
    f_kcs = (zukron3(id,id,Om1) @ f_kxy) * ( polsz[0] ) + ( f_kxy * polsz[1] ) + ( zukron3(id,id,sm1) @ f_kxy ) * (polsz[2]) + ( zukron3(id,id,O2) @ f_kxy ) * (polsz[3]) 
    f_kcs = f_kcs.round(eps)

    return f_kcs

def d_coeff_mat2(M, order=0):
    if order == 0:
        return M
    elif order == 1:
        return M[:, 1:] * tn.tensor([1, 2], dtype=M.dtype)
    elif order == 2:
        return M[:, 2:] * tn.tensor([2], dtype=M.dtype)
    else:
        raise ValueError("Only derivative orders 0, 1, and 2 are supported.")
    
def qtt_skquad3d_p(mps, fscale, eps = 1e-15,epsilon = 0.1,boundary='lineare',p_derivative=[0,0,0]):

    ni = len(mps.N)//3
    nc = fscale - ni 
    # Final corrected B-spline matrices (4 samples × 3 monomial terms)
    mk1 = tn.tensor([
        [1/8, -1/2, 1/2],
        [3/4,  0.0, -1.0],
        [1/8,  1/2, 1/2],
        [0.0,  0.0, 0.0]
    ], dtype=tn.float64)
    mk2 = tn.tensor([
        [0.0,  0.0, 0.0],
        [9/8,  -3/2, 1/2],
        [-1/4,  2.0, -1],
        [1/8,  -1/2, 1/2]], dtype=tn.float64)

    id0 = I_qtt(ni)
    sm10 = R_qtt( 2**ni -1, ni)
    ones = tntt.ones([1]*ni)
    onesf = tntt.ones([2]*nc)
    sm10 = P_qtt( 2**ni -1, ni)
    O20 = P_qtt( 2**ni -2, ni)
    Om10 = P_qtt( 1, ni)



    def qtt2pol(i,d=0):
        m1 = d_coeff_mat2(mk1, d)  
        m2 = d_coeff_mat2(mk2, d)  
        phi0 = hs(nc,'1')*tntt.TT(qtt_polynomial_cores(m1[i], nc)) 
        phi1 = hs(nc,'0')*tntt.TT(qtt_polynomial_cores(m2[i], nc)) 
        return (phi0+phi1).round(eps)
    

    polsx = [tntt.kron( ones, zukron3(qtt2pol(i,p_derivative[0]), onesf,onesf) ).round(eps) for i in range(4)]
    polsy = [tntt.kron( ones, zukron3( onesf , qtt2pol(i,p_derivative[1]), onesf )).round(eps) for i in range(4)]
    polsz = [tntt.kron( ones, zukron3( onesf , onesf , qtt2pol(i,p_derivative[2]) )).round(eps) for i in range(4)]
    
    zones = zukron3(onesf, onesf, onesf)

    oneso = tntt.eye([2]*nc)
    id = tntt.kron(id0,oneso)
    sm1 = tntt.kron(sm10,oneso)
    Om1 = tntt.kron(Om10,oneso)
    O2 = tntt.kron(O20,oneso)

    oneso = tntt.eye([2]*nc)
    id = tntt.kron(id0,oneso)
    sm1 = tntt.kron(sm10,oneso)
    Om1 = tntt.kron(Om10,oneso)
    O2 = tntt.kron(O20,oneso)
    mps = tntt.kron(mps, zones )

    #interpolate y
    f_ky = (zukron3(id,Om1,id) @ mps) * ( polsy[0] ) + ( mps * polsy[1] ) + ( zukron3(id,sm1,id) @ mps ) * (polsy[2]) + ( zukron3(id,O2,id) @ mps ) * (polsy[3]) 
    f_ky = f_ky.round(eps)

    #interpolate x
    f_kxy =  (zukron3(Om1,id,id) @ f_ky) *( polsx[0] ) + ( f_ky *  polsx[1] ) + ( zukron3(sm1,id,id) @ f_ky ) * (polsx[2]) +  ( zukron3(O2,id,id) @ f_ky ) * ( polsx[3])
    f_kxy = f_kxy.round(eps)

    #interpolate z
    f_kcs = (zukron3(id,id,Om1) @ f_kxy) * ( polsz[0] ) + ( f_kxy * polsz[1] ) + ( zukron3(id,id,sm1) @ f_kxy ) * (polsz[2]) + ( zukron3(id,id,O2) @ f_kxy ) * (polsz[3]) 
    f_kcs = f_kcs.round(eps)

    return f_kcs

def gen_noisy_qtt(Nscales,nrank,cscale=2,var=1,dims=3,pdim=2):
    noises = []
    for scale in range(cscale,Nscales):
        noises.append(tntt.randn([pdim]*dims*scale,[1]+[nrank]*(dims*scale-1)+[1],var=var).to_qtt().round(rmax=5) ) 
    return noises


def gen_qTT_cascade_3d_p(Nscales=10, nrank=10, noise_scale=5,noctaves=5,  levels=None, seed=None,epsilon=0.1 , method = 'skc', eps=1e-10,var=1,order=1, field='stream'):

    if levels is None:
        levels = Nscales
    if seed is not None:
        tn.manual_seed(seed)

    # Initialize the stream function uniformly.
    noise_scale *=3
    noisex =   tntt.randn([2]*noise_scale,[1]+[nrank]*(noise_scale-1)+[1],var=var)
    noisey =   tntt.randn([2]*noise_scale,[1]+[nrank]*(noise_scale-1)+[1],var=var)
    noisez =   tntt.randn([2]*noise_scale,[1]+[nrank]*(noise_scale-1)+[1],var=var)

    if field == 'stream':

        base_scaling = 2.0 ** (-4.0 / 3.0)
        # Interpolate to full resolution using linear interpolation.
        if method =='linear':
            raise Exception('Not implemented')

        # Interpolate to full resolution using cuadratic interpolation.
        elif method == 'cuadratic':
            raise Exception('Not implemented')

        # Interpolate to full resolution using splines interpolation

        elif method == 'skc':
            smooth_mpsx =   qtt_skcubic3d_p(noisex,Nscales, eps=eps, epsilon=epsilon, order=order)
            smooth_mpsy =  qtt_skcubic3d_p(noisey,Nscales, eps=eps, epsilon=epsilon, order=order)
            smooth_mpsz =  qtt_skcubic3d_p(noisez,Nscales, eps=eps, epsilon=epsilon, order=order)
        
        elif method == 'skq':
            smooth_mpsx =  qtt_skquad3d_p(noisex,Nscales, eps=eps, epsilon=epsilon)
            smooth_mpsy =  qtt_skcubic3d_p(noisey,Nscales, eps=eps, epsilon=epsilon)
            smooth_mpsz =  qtt_skquad3d_p(noisez,Nscales, eps=eps, epsilon=epsilon)

        r_mpsx = smooth_mpsx
        r_mpsy = smooth_mpsy
        r_mpsz = smooth_mpsz

        Ax = smooth_mpsx
        Ay = smooth_mpsy
        Az = smooth_mpsz

        for k in range(1,noctaves):

            r_mpsx = reduce(reduce(reduce(r_mpsx,0),0),0)
            re_mpsx = tntt.kron(tntt.ones([2]*3*k),r_mpsx)
            Ax += base_scaling**k * re_mpsx

            r_mpsy = reduce(reduce(reduce(r_mpsy,0),0),0)
            re_mpsy = tntt.kron(tntt.ones([2]*3*k),r_mpsy)
            Ay += base_scaling**k * re_mpsy

            r_mpsz = reduce(reduce(reduce(r_mpsz,0),0),0)
            re_mpsz = tntt.kron(tntt.ones([2]*3*k),r_mpsz)
            Az += base_scaling**k * re_mpsz
            

        Ax = Ax.round(eps)
        Ay = Ay.round(eps)
        Az = Az.round(eps)

        return Az, Ay, Az

    elif field == 'velocity':
        base_scaling = 2.0 ** (-1.0/3.0)



        # Interpolate to full resolution using linear interpolation.
        if method =='linear':
            raise Exception('Not implemented')

        # Interpolate to full resolution using cuadratic interpolation.
        elif method == 'cuadratic':
            raise Exception('Not implemented')

        # Interpolate to full resolution using splines interpolation

        elif method == 'skc':
            pyAx =  qtt_skcubic3d_p(noisex,Nscales,  eps=eps, epsilon=epsilon, order=order, p_derivative=[0,1,0])
            pzAx =  qtt_skcubic3d_p(noisex,Nscales,  eps=eps, epsilon=epsilon, order=order,  p_derivative=[0,0,1])

            pxAy =  qtt_skcubic3d_p(noisey,Nscales,  eps=eps, epsilon=epsilon, order=order,  p_derivative=[1,0,0])
            pzAy =  qtt_skcubic3d_p(noisey,Nscales,  eps=eps, epsilon=epsilon, order=order,  p_derivative=[0,0,1])

            pxAz =  qtt_skcubic3d_p(noisez,Nscales,  eps=eps, epsilon=epsilon, order=order,  p_derivative=[1,0,0])
            pyAz =  qtt_skcubic3d_p(noisez,Nscales,  eps=eps, epsilon=epsilon, order=order,  p_derivative=[0,1,0])
        elif method == 'skq':
            pyAx =   qtt_skquad3d_p(noisex,Nscales,  eps=eps, epsilon=epsilon,  p_derivative=[0,1,0])
            pzAx =   qtt_skquad3d_p(noisex,Nscales,  eps=eps, epsilon=epsilon,  p_derivative=[0,0,1])

            pxAy =  qtt_skquad3d_p(noisey,Nscales,  eps=eps, epsilon=epsilon,  p_derivative=[1,0,0])
            pzAy =  qtt_skquad3d_p(noisey,Nscales,  eps=eps, epsilon=epsilon,  p_derivative=[0,0,1])

            pxAz =  qtt_skquad3d_p(noisez,Nscales,  eps=eps, epsilon=epsilon,  p_derivative=[1,0,0])
            pyAz =  qtt_skquad3d_p(noisez,Nscales,  eps=eps, epsilon=epsilon,  p_derivative=[0,1,0])

        vx = pyAz - pzAy
        vy = (-1)*pxAz + pzAx
        vz = pxAy - pyAx 

        r_mpsx = vx
        r_mpsy = vy
        r_mpsz = vz

        for k in range(1,noctaves):
            print('octave',k)
            r_mpsx = reduce(reduce(reduce(r_mpsx,0),0),0)
            re_mpsx = tntt.kron(tntt.ones([2]*3*k),r_mpsx)
            vx += base_scaling**k * re_mpsx

            r_mpsy = reduce(reduce(reduce(r_mpsy,0),0),0)
            re_mpsy = tntt.kron(tntt.ones([2]*3*k),r_mpsy)
            vy += base_scaling**k * re_mpsy

            r_mpsz = reduce(reduce(reduce(r_mpsz,0),0),0)
            re_mpsz = tntt.kron(tntt.ones([2]*3*k),r_mpsz)
            vz += base_scaling**k * re_mpsz

        vy = vy.round(eps)
        vx = vx.round(eps)
        vz = vz.round(eps)

        return vx, vy, vz
    else:
        raise Exception('Field not implemented')



def gen_qTT_cascade_3d(Nscales=10, nrank=10, levels=None, seed=None,epsilon=0.1 , method = 'skc', eps=1e-10,var=1,order=1, field='stream'):

    if levels is None:
        levels = Nscales
    if seed is not None:
        tn.manual_seed(seed)

    # Initialize the stream function uniformly.
    noisex = gen_noisy_qtt(levels,nrank,var=var,cscale=2,dims=1,pdim=8)
    noisey = gen_noisy_qtt(levels,nrank,var=var,cscale=2,dims=1,pdim=8)
    noisez = gen_noisy_qtt(levels,nrank,var=var,cscale=2,dims=1,pdim=8)

    if field == 'stream':
        Ax = 0
        Ay = 0
        Az = 0
        base_scaling = 2.0 ** (-4.0 / 3.0)
        for i in range(len(noisex)):
            scale = i + 2
            am = (base_scaling**scale) * epsilon 
            # Interpolate to full resolution using linear interpolation.
            if method =='linear':
                raise Exception('Not implemented')

            # Interpolate to full resolution using cuadratic interpolation.
            elif method == 'cuadratic':
                raise Exception('Not implemented')

            # Interpolate to full resolution using splines interpolation

            elif method == 'skc':
                smooth_mpsx =  am * qtt_skcubic3d_p(noisex[i],Nscales, eps=eps, epsilon=epsilon, order=order)
                smooth_mpsy = am * qtt_skcubic3d_p(noisey[i],Nscales, eps=eps, epsilon=epsilon, order=order)
                smooth_mpsz = am * qtt_skcubic3d_p(noisez[i],Nscales, eps=eps, epsilon=epsilon, order=order)
            
            elif method == 'skq':
                smooth_mpsx = am * qtt_skquad3d_p(noisex[i],Nscales, eps=eps, epsilon=epsilon)
                smooth_mpsy = am * qtt_skcubic3d_p(noisey[i],Nscales, eps=eps, epsilon=epsilon)
                smooth_mpsz = am * qtt_skquad3d_p(noisez[i],Nscales, eps=eps, epsilon=epsilon)

            Ax += smooth_mpsx
            Ax = Ax.round(eps)

            Ay += smooth_mpsy
            Ay = Ay.round(eps)

            Az += smooth_mpsz
            Az = Az.round(eps)

        return Az, Ay, Az

    elif field == 'velocity':
        base_scaling = 2.0 ** (-1.0/3.0)
        #pyAx = 0
        #pzAx = 0
        #pxAy = 0
        #pzAy = 0
        #pxAz = 0
        #pyAz = 0
        vx = 0 #epsilon* (base_scaling/2)**Nscales * tntt.randn([8]*Nscales,[1]+[nrank]*(Nscales-1)+[1],var=var)
        vy = 0 #epsilon* (base_scaling/2)**Nscales * tntt.randn([8]*Nscales,[1]+[nrank]*(Nscales-1)+[1],var=var)
        vz = 0 #epsilon* (base_scaling/2)**Nscales * tntt.randn([8]*Nscales,[1]+[nrank]*(Nscales-1)+[1],var=var)
        for i in range(len(noisex)):
            scale = i + 2
            am = (base_scaling**scale) * epsilon 
            # Interpolate to full resolution using linear interpolation.
            if method =='linear':
                raise Exception('Not implemented')

            # Interpolate to full resolution using cuadratic interpolation.
            elif method == 'cuadratic':
                raise Exception('Not implemented')

            # Interpolate to full resolution using splines interpolation

            elif method == 'skc':
                pyAx =  qtt_skcubic3d_p(am *noisex[i],Nscales,  eps=eps, epsilon=epsilon, order=order, p_derivative=[0,1,0])
                pzAx =  qtt_skcubic3d_p(am *noisex[i],Nscales,  eps=eps, epsilon=epsilon, order=order,  p_derivative=[0,0,1])

                pxAy =  qtt_skcubic3d_p(am *noisey[i],Nscales,  eps=eps, epsilon=epsilon, order=order,  p_derivative=[1,0,0])
                pzAy =  qtt_skcubic3d_p(am *noisey[i],Nscales,  eps=eps, epsilon=epsilon, order=order,  p_derivative=[0,0,1])

                pxAz =  qtt_skcubic3d_p(am *noisez[i],Nscales,  eps=eps, epsilon=epsilon, order=order,  p_derivative=[1,0,0])
                pyAz =  qtt_skcubic3d_p(am *noisez[i],Nscales,  eps=eps, epsilon=epsilon, order=order,  p_derivative=[0,1,0])
            elif method == 'skq':
                pyAx =   qtt_skquad3d_p(am *noisex[i],Nscales,  eps=eps, epsilon=epsilon,  p_derivative=[0,1,0])
                pzAx =   qtt_skquad3d_p(am *noisex[i],Nscales,  eps=eps, epsilon=epsilon,  p_derivative=[0,0,1])

                pxAy =  qtt_skquad3d_p(am *noisey[i],Nscales,  eps=eps, epsilon=epsilon,  p_derivative=[1,0,0])
                pzAy =  qtt_skquad3d_p(am *noisey[i],Nscales,  eps=eps, epsilon=epsilon,  p_derivative=[0,0,1])

                pxAz =  qtt_skquad3d_p(am *noisez[i],Nscales,  eps=eps, epsilon=epsilon,  p_derivative=[1,0,0])
                pyAz =  qtt_skquad3d_p(am *noisez[i],Nscales,  eps=eps, epsilon=epsilon,  p_derivative=[0,1,0])


            vx += pyAz - pzAy
            vy += (-1)*pxAz + pzAx
            vz += pxAy - pyAx

        vy = vy.round(eps)
        vx = vx.round(eps)
        vz = vz.round(eps)

        return vx, vy, vz
    else:
        raise Exception('Field not implemented')
    


def linear_i(mps, fscale, f_boundary, eps = 1e-15,epsilon = 0.1):
    """ Liner MPS interpolation
    """
    ni = len(mps.N)
    nc = fscale - ni 
    
    unif = X_qtt(ni)
    phi1 = tntt.TT(qtt_polynomial_cores([1,-1], nc))
    phi2 = tntt.TT(qtt_polynomial_cores([0,1], nc))
    sm = R_qtt( 2**ni -1, ni)
    id = I_qtt(ni)
    smy = zkron( id , sm)
    smx = zkron(sm,id)
    smxy = zkron(sm,sm)

    delta = dmps(2**ni -1,ni)

    if f_boundary[0] == 'gaussian':
        scale = ni
        base_scaling = 2.0 ** (-4.0 / 3.0)
        r = f_boundary[1]
        corner = 1 + (base_scaling**scale)*epsilon*np.random.randn()
        by = 1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]).round(eps)
        bx = 1 +(base_scaling**scale) * epsilon *tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]).round(eps)
    
    elif f_boundary == 'zero':
        corner = 1
        by = tntt.ones([2]*ni)
        bx = tntt.ones([2]*ni)

    else:
        by = tntt.TT( f_boundary([ unif.full().flatten(), tn.ones(2**ni)]), [2]*ni)
        bx = tntt.TT( f_boundary([ tn.ones(2**ni), unif.full().flatten()]), [2]*ni)
        corner = f_boundary([tn.tensor(0),tn.tensor(0)])

    rmps = tntt.kron( mps, zkron( phi1 , phi1 ) ) + tntt.kron( smy @ mps  + zkron(by,delta) , zkron( phi1, phi2 ) )

    rmps += tntt.kron( smx @ mps + zkron(delta,bx), zkron( phi2 , phi1 ) ) + tntt.kron( smxy @ mps + zkron( sm @ by , delta ) + zkron( delta , sm @ bx ) + zkron( delta , delta)* corner, zkron( phi2 , phi2 ) )
   
    rmps = rmps.round(eps)
    return rmps


def cuadratic_i(mps, fscale, f_boundary, eps = 1e-15,epsilon = 0.1):
    # Quadratic 2d mps interpolation
    ni = len(mps.N)
    nc = fscale - ni + 1
    
    phi1 = tntt.TT(qtt_polynomial_cores([1,-3,2], nc))
    phi2 = tntt.TT(qtt_polynomial_cores([0,4,-4], nc))
    phi3 = tntt.TT(qtt_polynomial_cores([0,-1,2], nc))


    fttr00 = reduce(mps,0)
    fttr10 = reduce(mps,2)
    fttr01 = reduce(mps,1)
    fttr11 = reduce(mps,3)

    if f_boundary[0] == 'gaussian':
        scale = ni
        base_scaling = 2.0 ** (-4.0 / 3.0)
        r = f_boundary[1]
        corner = 1 + (base_scaling**scale)*epsilon*np.random.randn()
        by = 1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]).round(eps)
        bx = 1 +(base_scaling**scale) * epsilon *tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]).round(eps)
        by0 = reduceg(by,0,-1)
        by1 = reduceg(by,1,-1)
        bx0 = reduceg(bx,0,-1)
        bx1 = reduceg(bx,1,-1)
    
    elif f_boundary == 'zero':
        corner = 1
        by = tntt.ones([2]*ni)
        bx = tntt.ones([2]*ni)
        by0 = tntt.ones([2]*(ni-1))
        by1 = tntt.ones([2]*(ni-1))
        bx0 = tntt.ones([2]*(ni-1))
        bx1 = tntt.ones([2]*(ni-1))

    else:
        unif = X_qtt(ni)
        by = tntt.TT( tn.tensor(fr([ unif.full().flatten(), tn.ones(2**(ni))]),dtype=tn.float64), [2]*(ni),eps=eps)
        bx = tntt.TT( tn.tensor(fr([ tn.ones(2**(ni)), unif.full().flatten()]),dtype=tn.float64), [2]*(ni),eps=eps)
        by0 = reduceg(by,0,-1)
        by1 = reduceg(by,1,-1)
        bx0 = reduceg(bx,0,-1)
        bx1 = reduceg(bx,1,-1)
        corner = f_boundary([tn.tensor(0),tn.tensor(0)])

    # define shift matrix
    delta = dmps( 2**(ni-1) - 1 , ni - 1)
    sm = R_qtt( 2**(ni-1) - 1 , ni - 1)
    id = I_qtt( ni-1 )

    smy = zkron(  id , sm )
    smx = zkron( sm , id )
    smxy = zkron( sm , sm )

    mask2 = tntt.kron( fttr00 , zkron( phi1,phi1 ) ) + tntt.kron(fttr10 , zkron( phi2,phi1 ) ) + tntt.kron(fttr01 , zkron( phi1 ,phi2 ) ) + tntt.kron( fttr11, zkron( phi2 ,phi2 ) )
    mask2 += tntt.kron(smy@fttr00  + zkron(by0,delta) , zkron( phi1,phi3 ) ) + tntt.kron(smx@fttr00 + zkron(delta,bx0), zkron( phi3,phi1 ) ) 
    mask2 += tntt.kron(smy@fttr10  + zkron(by1,delta), zkron( phi2,phi3 ) ) + tntt.kron(smx@fttr01 + zkron(delta,bx1) , zkron( phi3,phi2 ) )
    mask2 += tntt.kron( smxy@fttr00  + smx@zkron(by0,delta) + smy@zkron(delta,bx0) + corner*zkron(delta,delta), zkron( phi3,phi3 ) )
    mask2 = mask2.round(eps)


    return mask2


def apply_local_op(mps,index,local_op):
    cores = mps.cores

    cores[index] = tn.einsum( 'abc, bd -> adc',cores[index],local_op)

    return tntt.TT(cores)

def kcubicspline_i(mps, fscale, f_boundary, eps = 1e-15,epsilon = 0.1):

    if not isinstance(f_boundary, tuple):
        f_boundary = [f_boundary, None]

    ni = len(mps.N)
    nc = fscale - ni 

    # 2D cubic kernel interpolation
    Mkc = tn.tensor([
        [0, 2, 0, 0],
        [-1, 0, 1, 0],
        [2, -5, 4, -1],
        [-1, 3, -3, 1]
    ], dtype=tn.float64) /2

    Mkct = Mkc.t()
    id = I_qtt(ni)

    sm1 = R_qtt( 2**ni -1, ni)
    sm2 = R_qtt( 2**ni -2, ni)
    smm1 = L_qtt( 1, ni)

    #minus operator
    Om1 = smm1 + 3*dmpo(0,0,ni) - 3*dmpo(0,1,ni) + dmpo(0,2,ni)
    #plus two operators
    O2 = sm2 - 3*dmpo(2**ni-1,2**ni-1,ni) + dmpo(2**ni-1,2**ni-2,ni)

    #boundary conditions
    delta = dmps(2**ni -1,ni)
    delta2 = dmps(2**ni -2,ni) + 3*dmps(2**ni -1,ni)

    if f_boundary[0] == 'gaussian':
        scale = ni
        base_scaling = 2.0 ** (-4.0 / 3.0)
        r = f_boundary[1]
        f11 = 1 + (base_scaling**scale)*epsilon*np.random.randn()
        by = (1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1])) * (1-delta) + f11*delta
        bx = (1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]) ) * (1-delta) + f11*delta

        by = by.round(1e-15)
        bx = by.round(1e-15)

        corner = f11*zkron(delta,delta)
        cornery = f11*zkron(delta , delta2)
        cornerx = f11*zkron(delta2 , delta)
        corner2 = f11*zkron(delta2 , delta2)

    
    elif f_boundary[0] == 'zero':
        f11 = 1
        by = tntt.ones([2]*ni)
        bx = tntt.ones([2]*ni)
        corner = f11*zkron(delta,delta)
        cornery = f11*zkron(delta , delta2)
        cornerx = f11*zkron(delta2 , delta)
        corner2 = f11*zkron(delta2 , delta2)


    else:
        unif = X_qtt(ni)
        by = tntt.TT( tn.tensor(fr([ unif.full().flatten(), tn.ones(2**(ni))]),dtype=tn.float64), [2]*(ni),eps=eps).to(dtype=tn.float64)
        bx = tntt.TT( tn.tensor(fr([ tn.ones(2**(ni)), unif.full().flatten()]),dtype=tn.float64), [2]*(ni),eps=eps).to(dtype=tn.float64)
        corner = Ff(1,1)*zkron(delta,delta)
        cornery = Ff(1,1)*zkron(delta , delta2)
        cornerx = Ff(1,1)*zkron(delta2 , delta)
        corner2 = Ff(1,1) * zkron(delta2, delta2)

    mby = zkron( by , delta )
    mbx = zkron( delta , bx )
    mby2 = zkron( by , delta2 )
    mbx2 = zkron( delta2 , bx )
    
    
    I4 = tn.eye(4,dtype=tn.float64)
    t4 = [ tntt.TT(I4[i]) for i in range(4)]

    mpsck = tntt.kron( mps, zkron( t4[1], t4[1] ) ) + tntt.kron( zkron(id,sm1)@mps + mby , zkron( t4[1],t4[2] ) ) + tntt.kron( zkron(sm1,id)@mps + mbx, zkron(t4[2],t4[1])) +  tntt.kron( zkron(sm1,sm1)@mps + zkron(sm1,id)@mby + zkron(id,sm1)@mbx + corner, zkron(t4[2],t4[2]))
    #mpsck = mpsck.round(eps)
    mpsck += tntt.kron(zkron(Om1, Om1) @ mps, zkron(t4[0], t4[0])) + tntt.kron(zkron(Om1, id) @ mps, zkron(t4[0], t4[1])) + tntt.kron(zkron(Om1, sm1) @ mps + zkron(Om1, id) @ mby, zkron(t4[0], t4[2])) + tntt.kron(zkron(id, Om1) @ mps, zkron(t4[1], t4[0])) + tntt.kron(zkron(sm1, Om1) @ mps + zkron(id, Om1) @ mbx, zkron(t4[2], t4[0]))
    #mpsck = mpsck.round(eps)
    mpsck += tntt.kron(zkron(O2, Om1) @ mps + zkron(id, Om1) @ mbx2, zkron(t4[3], t4[0])) + tntt.kron(zkron(Om1, O2) @ mps + zkron(Om1, id) @ mby2, zkron(t4[0], t4[3])) + tntt.kron(zkron(O2, id) @ mps + mbx2, zkron(t4[3], t4[1])) + tntt.kron(zkron(id, O2) @ mps + mby2, zkron(t4[1], t4[3]))
    #mpsck = mpsck.round(eps)
    mpsck += tntt.kron( zkron(O2, sm1) @ mps + zkron(id, sm1) @ mbx2 + zkron(O2, id) @ mby + cornerx, zkron(t4[3], t4[2]) ) + tntt.kron( zkron(sm1, O2) @ mps + zkron(id, O2) @ mbx + cornery + zkron(sm1, id) @ mby2, zkron(t4[2], t4[3]))
    #mpsck = mpsck.round(eps)
    mpsck += tntt.kron( zkron(O2, O2) @ mps + zkron(id, O2) @ mbx2 + zkron(O2, id) @ mby2 + corner2, zkron(t4[3], t4[3]))
    mpsck = mpsck.round(eps)

    pols = [tntt.kron( t4[i], tntt.TT(qtt_polynomial_cores(Mkct[i], nc)) ) for i in range(4)]
    Ps = sum(pols).round(1e-15)
    Pz = zkron(Ps,Ps).round(1e-15)

    mpscks = connect(mpsck,Pz,pd=16).round(eps)

    return mpscks


def acubicspline_i(mps, fscale, f_boundary, eps = 1e-15,epsilon = 0.1):
    ni = len(mps.N)
    nc = fscale - ni 
    #Generate approximation
    M = tn.tensor([
        [1, 1, 0, 0],
        [0, 1, 1, 1],
        [0, 1, 0, 2],
        [0, 1, 0, 3]
    ], dtype=tn.float64)

    Mi = M.inverse()

    id = I_qtt(ni)
    delta = dmps(2**ni -1,ni)
    sm = R_qtt(2**(ni)-1, ni)

    smx = zkron(sm,id)
    smy = zkron( id , sm)
    smxy = zkron( sm , sm)

    Dop = R_qtt( 2**ni -1, ni,dtype = tn.float64) - L_qtt( 1, ni ,dtype = tn.float64) - 2*dmpo(0,0,ni) + dmpo(0,1,ni) +  2*dmpo(2**ni -1,2**ni -1,ni) - dmpo(2**ni -1,2**ni -2,ni)
    Dop = (Dop/2).round(1e-15)
    #Dop = R_qtt( 2**p -1, p,dtype = tn.float64) - id +  2*dmpo(2**p -1,2**p -1,p) - dmpo(2**p -1,2**p -2,p)
    #Dop = (Dop).round(1e-15)
    Dx = zkron( Dop,id)
    Dy = zkron( id,Dop)
    Dxy = zkron( Dop,Dop)

    if f_boundary[0] == 'gaussian':
        scale = ni
        base_scaling = 2.0 ** (-4.0 / 3.0)
        r = f_boundary[1]
        corner = 1 + (base_scaling**scale)*epsilon*np.random.randn()
        by = 1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]).round(eps)
        bx = 1 + (base_scaling**scale) * epsilon *tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]).round(eps)
    
    elif f_boundary == 'zero':
        corner = 1
        by = tntt.ones([2]*ni)
        bx = tntt.ones([2]*ni)

    else:
        unif = X_qtt(ni)
        by = tntt.TT( tn.tensor(fr([ unif.full().flatten(), tn.ones(2**(ni))]),dtype=tn.float64), [2]*(ni),eps=eps).to(dtype=tn.float64)
        bx = tntt.TT( tn.tensor(fr([ tn.ones(2**(ni)), unif.full().flatten()]),dtype=tn.float64), [2]*(ni),eps=eps).to(dtype=tn.float64)
        corner = Ff(1,1)*zkron(delta,delta)

    #Geneare f matrix
    I4 = tn.eye(4,dtype=tn.float64)
    t4 = [ tntt.TT(I4[i],[4]) for i in range(4)]

    ftt = tntt.kron( mps, zkron(t4[0],t4[0]) ) + tntt.kron( smy@mps + zkron(by,delta),  zkron(t4[0], t4[1] )) + tntt.kron(smx@mps + zkron(delta,bx), zkron(t4[1],t4[0]) ) + tntt.kron(smxy@mps + smx@zkron(by,delta)+smy@zkron(delta,bx) + corner*zkron(delta,delta), zkron(t4[1],t4[1]) )

    dxmask = (Dx @ mps).round(1e-15)
    dxftt = tntt.kron(dxmask, zkron(t4[2],t4[0]) ) + tntt.kron(smy@dxmask, zkron(t4[2],t4[1]) ) + tntt.kron(smx@dxmask, zkron(t4[3],t4[0])) + tntt.kron(smxy@dxmask, zkron(t4[3],t4[1]) )
    dxftt = dxftt.round(1e-15)

    dymask = (Dy @ mps).round(1e-15)
    dyftt = tntt.kron(dymask, zkron(t4[0],t4[2])) + tntt.kron(smy@dymask, zkron(t4[0],t4[3])) + tntt.kron(smx@dymask, zkron(t4[1],t4[2]) ) + tntt.kron(smxy@dymask,zkron(t4[1],t4[3]) )
    dyftt = dyftt.round(1e-15)

    dxymask = (Dxy @ mps).round(1e-15)
    dxyftt = tntt.kron(dxymask, zkron(t4[2],t4[2])) + tntt.kron(smy@dxymask, zkron(t4[2],t4[3])) + tntt.kron(smx@dxymask, zkron(t4[3],t4[2])) + tntt.kron(smxy@dxymask, zkron(t4[3],t4[3]) )
    dxyftt = dxyftt.round(1e-15)
    #Geneare f matrix

    fmtt = ftt + dxftt + dyftt + dxyftt
    fmtt = fmtt.round(1e-15)
    #fmtt = apply_local_op(fmtt,-1,Mi)
    #fmtt = apply_local_op(fmtt,0,Mi)
    pols = [tntt.kron( t4[i], tntt.TT(qtt_polynomial_cores(Mi[i], nc)) ) for i in range(4)]
    Ps = sum(pols)
    Pz = zkron(Ps,Ps).round(1e-15)

    mpscks = connect(ftt,Pz,pd=16).round(eps)

    return mpscks


def ncubicspline_i(mps, fscale, f_boundary, eps = 1e-15,epsilon = 0.1):
    # 2D exact cspline mps implementation

    if not isinstance(f_boundary, tuple):
        f_boundary = [f_boundary, None]

    ni = len(mps.N)
    nc = fscale - ni 

    #Exact derivatives
    hh = 1
    H = 2**ni
    #operators
    Sp = R_qtt(2**(ni)-1, ni)
    Sm = L_qtt(1, ni)
    Opb = 4*tntt.eye([2]*ni) + Sp + Sm - dmpo(0,1,ni) 
    Opb = (Opb).round(1e-15)
    rhsOp = Sp - Sm - dmpo(0,1,ni) 
    rhsOp = (3*rhsOp/hh).round(1e-15)
    id = I_qtt(ni)
    # bd mpss
    de0 = dmps(0,ni)
    de1 = dmps(2**ni-1,ni)

    if f_boundary[0] == 'gaussian':
        scale = ni
        base_scaling = 2.0 ** (-4.0 / 3.0)
        r = f_boundary[1]
        corner = 1 + (base_scaling**scale)*epsilon*np.random.randn()
        # Boundary conditions        
        P0 = (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]).round(eps)/H
        P1 = (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]).round(eps)/H
        P1y = (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]).round(eps)/H
        Q0 = (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]).round(eps)/H
        Q1 = (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]).round(eps)/H
        Q1x = (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]).round(eps)/H
        U1x = 1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]).round(eps)
        U1y = 1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]).round(eps)

        #bd S, P 
        s00 = (base_scaling**scale)*epsilon*np.random.randn()
        s01 = (base_scaling**scale)*epsilon*np.random.randn()
        s10 = (base_scaling**scale)*epsilon*np.random.randn()
        s11 = (base_scaling**scale)*epsilon*np.random.randn()
        p01 = (base_scaling**scale)*epsilon*np.random.randn()
        p11 = (base_scaling**scale)*epsilon*np.random.randn()
        q10 = (base_scaling**scale)*epsilon*np.random.randn()
        q11 = (base_scaling**scale)*epsilon*np.random.randn()
        u11 = 1 + (base_scaling**scale)*epsilon*np.random.randn()

    elif f_boundary[0] == 'zero':
        # Boundary conditions        
        P0 = tntt.zeros([2]*ni, dtype=tn.float64)/H
        P1 = tntt.zeros([2]*ni, dtype=tn.float64)/H
        P1y = tntt.zeros([2]*ni, dtype=tn.float64)/H
        Q0 = tntt.zeros([2]*ni, dtype=tn.float64)/H
        Q1x = tntt.zeros([2]*ni, dtype=tn.float64)/H
        Q1 = tntt.zeros([2]*ni, dtype=tn.float64)/H
        U1x = tntt.ones( [2]*ni, dtype=tn.float64)
        U1y = tntt.ones( [2]*ni, dtype=tn.float64)

        #bd S, P 
        s00 = 0
        s01 = 0
        s10 = 0
        s11 = 0
        p01 = 0
        p11 = 0
        q10 = 0
        q11 = 0
        u11 = 1


    else:

        # Boundary conditions
        unif = X_qtt(ni)
        f = f_boundary[0]
        pdx = f_boundary[1][0]
        pdy = f_boundary[1][1]
        pdxy = f_boundary[1][2]
        
        P0 = tntt.TT( tn.tensor(pdx(unif.full(),0),dtype=tn.float64), [2]*ni,eps=1e-15).round(1e-15)/H
        P1 = tntt.TT( tn.tensor(pdx(unif.full(),1),dtype=tn.float64), [2]*ni,eps=1e-15).round(1e-15)/H
        P1y = tntt.TT( tn.tensor(pdxy(unif.full(),1),dtype=tn.float64), [2]*p,eps=1e-15).round(1e-15)/H
        Q0 = tntt.TT( tn.tensor(pdy(unif.full(),0),dtype=tn.float64), [2]*ni,eps=1e-15).round(1e-15)/H
        Q1 = tntt.TT( tn.tensor(pdy(unif.full(),1),dtype=tn.float64), [2]*ni,eps=1e-15).round(1e-15)/H
        U1x = tntt.TT( tn.tensor( f(1,unif.full() )  ,dtype=tn.float64), [2]*ni,eps=1e-15).round(1e-15)
        U1y = tntt.TT( tn.tensor(  f(unif.full(),1)  ,dtype=tn.float64), [2]*ni,eps=1e-15).round(1e-15)
        Q1x = tntt.TT( tn.tensor( pdxy(unif.full(),1),dtype=tn.float64), [2]*ni,eps=1e-15).round(1e-15)/H

        #bd S, P 
        s00 = pdxy(0,0)/H**2
        s01 = pdxy(0,1)/H**2
        s10 = pdxy(1,0)/H**2
        s11 = pdxy(1,1)/H**2
        p01 = pdx(0,1)/H
        p11 = pdx(1,1)/H
        q10 = pdy(1,0)/H
        q11 = pdy(1,1)/H
        u11 = f(1,1)
    
    corner = u11
    #p operators
    Pop = zkron( Opb , id )
    rhsopx = zkron( rhsOp , id )

    #q operators
    Qop = zkron( id , Opb )
    rhsopy = zkron( id , rhsOp )

    #RHS
    #p
    rhsp = rhsopx @ mps + 4*zkron( de0, P0) + (3/hh)*zkron( de1 , U1x ) - zkron( de1, P1)
    #rhsp = rhsp.round(1e-15)

    #q
    rhsq = rhsopy @ mps + 4*zkron( Q0, de0) + (3/hh)*zkron(U1y, de1 ) - zkron( Q1, de1)
    rhsq = rhsq.round(1e-15)


    #solve the systems
    Pmps = tntt.solvers.amen_solve(Pop, rhsp, eps=1e-15,kickrank=10,nswp=30).round(1e-15)
    Qmps = tntt.solvers.amen_solve(Qop, rhsq, eps=1e-15,kickrank=10,nswp=30).round(1e-15)

    # solve boundary S

    rhss0 = rhsOp @ P0 + 4*de0*s00 + (3/hh)*de1* p01  - de1*s01
    S0x = tntt.solvers.amen_solve(Opb, rhss0, eps=1e-15,kickrank=2,nswp=30).round(1e-15)

    rhss1 = rhsOp @ P1 + 4*de0*s10 +  (3/hh)*de1* p11  - de1*s11
    S1x = tntt.solvers.amen_solve(Opb, rhss1, eps=1e-15,kickrank=2,nswp=30).round(1e-15)

    ops = Opb
    rhss1y = rhsOp @ Q1 + 4*de0*s01 +  (3/hh)*de1* q11  - de1*s11
    S1y = tntt.solvers.amen_solve(ops, rhss1y, eps=1e-15,kickrank=2,nswp=30).round(1e-15)

    #Q10
    #rhsq10 = rhsOp @ U1x + 4*q10*de0 + (3/hh)*u11*de1 - de1*q11
    #rhsq10 = rhsq10.round(1e-15)
    #Q1y = tntt.solvers.amen_solve(Opb, rhsq10, eps=1e-15,kickrank=2,nswp=30).round(1e-15)

    #build S
    rhss = rhsopx @ Qmps + 4*zkron( de0, S0x) + (3/hh)*zkron( de1 , Q1x ) - zkron(de1, S1x)
    rhss = rhss.round(1e-15)

    # solve S
    Smps = tntt.solvers.amen_solve(Pop, rhss, eps=1e-15,kickrank=5,nswp=30).round(1e-15)

    #Generate approximation
    M = tn.tensor([
        [1, 1, 0, 0],
        [0, 1, 1, 1],
        [0, 1, 0, 2],
        [0, 1, 0, 3]
    ], dtype=tn.float64)

    Mi = M.inverse()

    id = I_qtt(ni)
    delta = dmps(2**ni -1,ni)
    sm = R_qtt(2**(ni)-1, ni)
    smx = zkron(sm,id)
    smy = zkron( id , sm)
    smxy = zkron(sm,sm)

    #boundary conditions
    by = U1y
    bx = U1x

    #Geneare f matrix
    I4 = tn.eye(4,dtype=tn.float64)
    t4 = [ tntt.TT(I4[i]) for i in range(4)]
    ftt = tntt.kron(mps,zkron(t4[0],t4[0])) + tntt.kron(smy@mps + zkron(by,delta), zkron(t4[0],t4[1])) + tntt.kron(smx@mps + zkron(delta,bx), zkron(t4[1],t4[0])) + tntt.kron(smxy@mps + smx@zkron(by,delta)+smy@zkron(delta,bx) + corner*zkron(delta,delta), zkron(t4[1],t4[1]) )
    ftt = ftt.round(1e-15)
    dxmask = Pmps
    dxftt = tntt.kron(dxmask, zkron(t4[2],t4[0])) + tntt.kron(smy@dxmask + zkron(P1y,delta), zkron(t4[2],t4[1])) + tntt.kron(smx@dxmask + zkron(delta,P1), zkron(t4[3],t4[0])) + tntt.kron(smy@zkron(delta,P1)+smxy@dxmask + smx@zkron(P1y,delta), zkron(t4[3],t4[1]) )
    dymask = Qmps
    dyftt = tntt.kron(dymask, zkron(t4[0],t4[2])) + tntt.kron(smy@dymask + zkron(Q1,delta), zkron(t4[0],t4[3])) + tntt.kron(smx@dymask+zkron(delta,Q1x), zkron(t4[1],t4[2])) + tntt.kron(smxy@dymask + smx@zkron(Q1,delta) + smy@zkron(delta,Q1x), zkron(t4[1],t4[3]) )
    dxymask = Smps
    dxyftt = tntt.kron(dxymask, zkron(t4[2],t4[2])) + tntt.kron(smy@dxymask + zkron(S1y,delta), zkron(t4[2],t4[3])) + tntt.kron(smx@dxymask + zkron(delta,S1x), zkron(t4[3],t4[2])) + tntt.kron(smxy@dxymask + smy@zkron(delta,S1x) +smx@zkron(S1y,delta), zkron(t4[3],t4[3]) )

    #Geneare f matrix

    fmtt = ftt + dxftt + dyftt + dxyftt
    fmtt = fmtt.round(1e-15)
    pols = [tntt.kron( t4[i], tntt.TT(qtt_polynomial_cores(Mi[i], nc)) ) for i in range(4)]
    Ps = sum(pols)
    Pz = zkron(Ps,Ps).round(1e-15)

    mpscks = connect(ftt,Pz,pd=16).round(eps)

    return mpscks

def skcubic_i(mps, fscale, f_boundary, eps = 1e-15,epsilon = 0.1 , order = 1, boundary = 'lineare'):

    if not isinstance(f_boundary, tuple):
        f_boundary = [f_boundary, None]

    ni = len(mps.N)
    nc = fscale - ni 

    id0 = I_qtt(ni)
    sm10 = R_qtt( 2**ni -1, ni)
    sm20 = R_qtt( 2**ni -2, ni)
    smm10 = L_qtt( 1, ni)
    ones = tntt.ones([1]*ni)
    onesf = tntt.ones([2]*nc)
    delta = dmps(2**ni -1,ni)
    deltae = tntt.kron(delta,onesf)

    if order == 1:
        # Build Kernel interpolant
        Mkc = tn.tensor([
            [0, 2, 0, 0],
            [-1, 0, 1, 0],
            [2, -5, 4, -1],
            [-1, 3, -3, 1]
        ], dtype=tn.float64) /2

        Mkct = Mkc.t()

        Om10 = smm10 + 3*dmpo(0,0,ni) - 3*dmpo(0,1,ni) + dmpo(0,2,ni) 
        O20 = sm20 - 3*dmpo(2**ni-1,2**ni-1,ni) + dmpo(2**ni-1,2**ni-2,ni)
        delta2 = dmps(2**ni -2,ni) + 3*dmps(2**ni -1,ni)
        delta2e = tntt.kron(delta2,onesf)
    elif order == 2:

        Mkct = tn.tensor([
            [1, -3, 3, -1],
            [4, 0, -6, 3],
            [1, 3, 3, -3],
            [0,0, 0, 1]
        ], dtype=tn.float64) /6

        Om10 = smm10 + 3*dmpo(0,0,ni) - 3*dmpo(0,1,ni) + dmpo(0,2,ni) 
        O20 = sm20 - 3*dmpo(2**ni-1,2**ni-1,ni) + dmpo(2**ni-1,2**ni-2,ni)
        delta2 = dmps(2**ni -2,ni) + 3*dmps(2**ni -1,ni)
        delta2e = tntt.kron(delta2,onesf)
    
        if boundary == 'lineare':
            Om10 = smm10 + 2*dmpo(0,0,ni) - dmpo(0,1,ni) 
            O20 = sm20 - dmpo(2**ni-1,2**ni-1,ni) 
            delta2 = dmps(2**ni -2,ni) + 2*dmps(2**ni -1,ni)
        elif boundary == 'mirror':
            Om10 = smm10 +  dmpo(0,1,ni) 
            O20 = sm20 + dmpo(2**ni-1,2**ni-1,ni) 
            delta2 = dmps(2**ni -2,ni) 
        elif boundary == 'clamped':
            Om10 = smm10 +  dmpo(0,0,ni) 
            O20 = sm20 
            delta2 = dmps(2**ni -2,ni) + dmps(2**ni -1,ni)


    if f_boundary[0] == 'gaussian':
        scale = ni
        base_scaling = 2.0 ** (-4.0 / 3.0)
        r = 10
        f11 = 1 + (base_scaling**scale) * epsilon * np.random.randn()
        bx = (1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]) ) * (1-delta) + f11*delta
        by = (1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1])) * (1-delta) + f11*delta
        corner = f11*delta
        corner2 = f11*delta2
    
    elif f_boundary[0] == 'zero':
        f11 = 1
        bx = tntt.ones([2]*ni)
        by = tntt.ones([2]*ni)
        corner = f11*delta
        corner2 = f11*delta2


    else:
        unif = X_qtt(ni)
        uniff = X_qtt(fscale)
        by = tntt.TT( tn.tensor(fr([ uniff.full().flatten(), tn.ones(2**(ni))]),dtype=tn.float64), [2]*(ni),eps=eps).to(dtype=tn.float64)
        bx = tntt.TT( tn.tensor(fr([ tn.ones(2**(ni)), unif.full().flatten()]),dtype=tn.float64), [2]*(ni),eps=eps).to(dtype=tn.float64)


    mbx = zkron( delta , bx ).round(eps)
    mbx2 = zkron( delta2 , bx ).round(eps)

    pols = [tntt.TT(qtt_polynomial_cores(Mkct[i], nc)) for i in range(4)]
    polsx = [tntt.kron( ones, zkron(tntt.TT(qtt_polynomial_cores(Mkct[i], nc)) , onesf) ).round(eps) for i in range(4)]
    polsy = [tntt.kron( ones, zkron( onesf , tntt.TT( qtt_polynomial_cores(Mkct[i], nc)) ) ).round(eps) for i in range(4)]
    
    zones = zkron(onesf, onesf)
    mps = tntt.kron(mps, zones )
    mbx = tntt.kron(mbx, zones )
    mbx2 = tntt.kron(mbx2,zones )

    oneso = tntt.eye([2]*nc)
    id = tntt.kron(id0,oneso)
    sm1 = tntt.kron(sm10,oneso)
    Om1 = tntt.kron(Om10,oneso)
    O2 = tntt.kron(O20,oneso)

    f_kx =  (zkron(Om1,id) @ mps) *( polsx[0] ) + ( mps *  polsx[1] ) + ( zkron(sm1,id) @ mps + mbx) * (polsx[2]) +  ( zkron(O2,id) @ mps + mbx2) * ( polsx[3])
    f_kx = f_kx.round(eps)

    By = tntt.kron( ( Om10 @ by) , pols[0] ) + tntt.kron( by , pols[1] ) +  tntt.kron( sm10 @ by + corner, pols[2]) +  tntt.kron( O20 @ by + corner2 ,  pols[3])
    By = By.round(eps)
    mby = zkron( By , deltae )
    mby2 = zkron( By , delta2e )
    
    f_kcs = (zkron(id,Om1) @ f_kx) * ( polsy[0] ) + ( f_kx * polsy[1] ) + ( zkron(id,sm1) @ f_kx + mby) * (polsy[2]) + ( zkron(id,O2) @ f_kx + mby2) * (polsy[3]) 
    f_kcs = f_kcs.round(eps)

    return f_kcs




def gen_TT_cascade(Nscales=10, nrank=10, levels=None, seed=None,epsilon=0.1 , method = 'linear', fnoise = None, eps=1e-10, order = 1):

    if levels is None:
        levels = Nscales
    if seed is not None:
        tn.manual_seed(seed)
    if fnoise == None:
        fnoise = 'gaussian'

    # Initialize the stream function uniformly.
    #psi = tntt.ones([4]*Nscales, dtype=tn.float64)
    base_scaling = 2.0 ** (-4.0 / 3.0)
    psi = 1 + (base_scaling**Nscales) * epsilon * ( tntt.randn([4]*Nscales,[1]+[nrank]*(Nscales-1)+[1]) )


    for scale in range(2,Nscales):
        coarse_mps = 1 + (base_scaling**scale) * epsilon * ( tntt.randn([4]*scale,[1]+[nrank]*(scale-1)+[1]) )
        coarse_mps = coarse_mps.round(eps)

        # Interpolate to full resolution using linear interpolation.
        if method =='linear':
            smooth_mps =  linear_i(coarse_mps,Nscales, fnoise, eps=eps, epsilon=epsilon)

        # Interpolate to full resolution using cuadratic interpolation.
        elif method == 'cuadratic':
            if scale == 2:
                smooth_mps = 0
            else:
                smooth_mps =  cuadratic_i(coarse_mps,Nscales, fnoise, eps=eps, epsilon=epsilon)

        # Interpolate to full resolution using splines interpolation.
        elif method == 'acs':
            smooth_mps = acubicspline_i(coarse_mps,Nscales, fnoise, eps=eps, epsilon=epsilon)
        
        elif method == 'kcs':
            smooth_mps = kcubicspline_i(coarse_mps,Nscales, fnoise, eps=eps, epsilon=epsilon, order=order)

        elif method == 'ncs':
            smooth_mps = ncubicspline_i(coarse_mps,Nscales, fnoise, eps=eps, epsilon=epsilon)

        elif method == 'skc':
            smooth_mps = skcubic_i(coarse_mps,Nscales, fnoise, eps=eps, epsilon=epsilon)
        

        psi += smooth_mps
    psi = psi.round(eps)

    return psi

def skcubic3d_i(mps, fscale, f_boundary, eps = 1e-15,epsilon = 0.1, order = 1, boundary = 'periodic', p_derivative = [0,0,0]):
    if not isinstance(f_boundary, tuple):
        f_boundary = (f_boundary, None)
    
    if boundary == 'periodic':
        f_boundary = ('periodic', None)

    ni = len(mps.N)
    nc = fscale - ni 
    id0 = I_qtt(ni)
    ones = tntt.ones([1]*ni)
    onesf = tntt.ones([2]*nc)
    delta = dmps(2**ni -1,ni)
    deltae = tntt.kron(delta,onesf)

    if order == 1:
        # Build Kernel interpolant
        Mkc = tn.tensor([
            [0, 2, 0, 0],
            [-1, 0, 1, 0],
            [2, -5, 4, -1],
            [-1, 3, -3, 1]
        ], dtype=tn.float64) /2
        Mkct = Mkc.t()

    elif order == 2:
        Mkct = tn.tensor([
            [1, -3, 3, -1],
            [4, 0, -6, 3],
            [1, 3, 3, -3],
            [0,0, 0, 1]
        ], dtype=tn.float64) /6

    if boundary == "periodic":
        sm10 = P_qtt( 2**ni -1, ni)
        O20 = P_qtt( 2**ni -2, ni)
        Om10 = P_qtt( 1, ni)

    else:    
        sm10 = R_qtt( 2**ni -1, ni)
        sm20 = R_qtt( 2**ni -2, ni)
        smm10 = L_qtt( 1, ni)
        if boundary == 'lineare':
            Om10 = smm10 + 2*dmpo(0,0,ni) - dmpo(0,1,ni) 
            O20 = sm20 - dmpo(2**ni-1,2**ni-1,ni) 
            delta2 = dmps(2**ni -2,ni) + 2*dmps(2**ni -1,ni)
        elif boundary == 'mirror':
            Om10 = smm10 +  dmpo(0,1,ni) 
            O20 = sm20 + dmpo(2**ni-1,2**ni-1,ni) 
            delta2 = dmps(2**ni -2,ni) 
        elif boundary == 'clamped':
            Om10 = smm10 +  dmpo(0,0,ni) 
            O20 = sm20 
            delta2 = dmps(2**ni -2,ni) + dmps(2**ni -1,ni)
        else:
            Om10 = smm10 + 3*dmpo(0,0,ni) - 3*dmpo(0,1,ni) + dmpo(0,2,ni) 
            O20 = sm20 - 3*dmpo(2**ni-1,2**ni-1,ni) + dmpo(2**ni-1,2**ni-2,ni)
            delta2 = dmps(2**ni -2,ni) + 3*dmps(2**ni -1,ni)
            delta2e = tntt.kron(delta2,onesf)

        delta2e = tntt.kron(delta2,onesf)


    if f_boundary[0] == 'gaussian':
        ob = tntt.ones([2]*ni)
        db1 = zkron(ob,delta)
        db2 = zkron(delta,ob)
        scale = ni
        base_scaling = 2.0 ** (-4.0 / 3.0)
        r = f_boundary[1]
        f11 = 1 + (base_scaling**scale)*epsilon*np.random.randn()
        lx = (1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]) )*(1-delta) + f11*delta
        lx = lx.round(eps)
        ly = (1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]) )*(1-delta) + f11*delta
        ly = ly.round(eps)
        lz = (1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]) )*(1-delta) + f11*delta
        lz = lz.round(eps)


        bxy = (1 + (base_scaling**scale) * epsilon * tntt.randn([4]*ni, [1]+[r]*(ni-1)+[1]) )
        bxy = ( bxy*(1-db1-db2) + zkron(delta,ly ) + zkron(lx,delta) ).round(eps)
        bxz = (1 + (base_scaling**scale) * epsilon * tntt.randn([4]*ni, [1]+[r]*(ni-1)+[1]) )
        bxz = (bxz*(1-db1-db2) + zkron(delta,lz) + zkron(lx,delta) ).round(eps)
        byz = (1 + (base_scaling**scale) * epsilon * tntt.randn([4]*ni, [1]+[r]*(ni-1)+[1]))
        byz = (byz*(1-db1-db2) + zkron(delta,lz) + zkron(ly,delta) ).round(eps)

        

        corner = f11*delta
        corner2 = f11*delta2
    
    elif f_boundary[0] == 'zero':
        f11 = 1
        ly = tntt.ones([2]*ni)
        lz = tntt.ones([2]*ni)
        lx = tntt.ones([2]*ni)
        bxy = tntt.ones([4]*ni)
        bxz = tntt.ones([4]*ni)
        byz = tntt.ones([4]*ni)
        corner = f11*delta
        corner2 = f11*delta2



    elif type(f_boundary[0]) == 'function':
        unif = X_qtt(ni)
        by = tntt.TT( tn.tensor(f_boundary([ unif.full().flatten(), tn.ones(2**(ni))]),dtype=tn.float64), [2]*(ni),eps=eps).to(dtype=tn.float64)
        bx = tntt.TT( tn.tensor(f_boundary([ tn.ones(2**(ni)), unif.full().flatten()]),dtype=tn.float64), [2]*(ni),eps=eps).to(dtype=tn.float64)
        f11 = f_boundary([tn.tensor(1),tn.tensor(1)])
        corner = f11*delta
        corner2 = f11* delta2
    
    Mx = d_coeff_mat(Mkct, p_derivative[0]) 
    My = d_coeff_mat(Mkct, p_derivative[1])
    Mz = d_coeff_mat(Mkct, p_derivative[2])

    polsx = [tntt.kron( ones, zkron3(tntt.TT(qtt_polynomial_cores(Mx[i], nc)) , onesf,onesf) ).round(eps) for i in range(4)]
    polsy = [tntt.kron( ones, zkron3( onesf , tntt.TT( qtt_polynomial_cores(My[i], nc)), onesf )).round(eps) for i in range(4)]
    polsz = [tntt.kron( ones, zkron3( onesf , onesf , tntt.TT( qtt_polynomial_cores(Mz[i], nc)) )).round(eps) for i in range(4)]
    
    zones3 = zkron3(onesf, onesf, onesf)
    zones2 = zkron(onesf, onesf)

    oneso = tntt.eye([2]*nc)
    id = tntt.kron(id0,oneso)
    sm1 = tntt.kron(sm10,oneso)
    Om1 = tntt.kron(Om10,oneso)
    O2 = tntt.kron(O20,oneso)
    mps = tntt.kron(mps, zones3 )

    if boundary == 'periodic':

        #interpolate y
        f_ky = (zkron3(id,Om1,id) @ mps) * ( polsy[0] ) + ( mps * polsy[1] ) + ( zkron3(id,sm1,id) @ mps ) * (polsy[2]) + ( zkron3(id,O2,id) @ mps ) * (polsy[3]) 
        f_ky = f_ky.round(eps)

        #interpolate x
        f_kxy =  (zkron3(Om1,id,id) @ f_ky) *( polsx[0] ) + ( f_ky *  polsx[1] ) + ( zkron3(sm1,id,id) @ f_ky ) * (polsx[2]) +  ( zkron3(O2,id,id) @ f_ky ) * ( polsx[3])
        f_kxy = f_kxy.round(eps)

        #interpolate z
        f_kcs = (zkron3(id,id,Om1) @ f_kxy) * ( polsz[0] ) + ( f_kxy * polsz[1] ) + ( zkron3(id,id,sm1) @ f_kxy ) * (polsz[2]) + ( zkron3(id,id,O2) @ f_kxy ) * (polsz[3]) 
        f_kcs = f_kcs.round(eps)

    else:
        mby0 = zkron( delta , bxz ).round(1e-15)    
        mby20 = zkron( delta2 , bxz ).round(1e-15)
        # index y boundary correctly
        nindices = sum( [ [3*i + 1, 3*i, 3*i+2] for i in range(ni) ], [])
        mby = tntt.reshape( tntt.permute(mby0.to_qtt(), nindices ,eps) , [8]*ni)
        mby2 = tntt.reshape( tntt.permute(mby20.to_qtt(), nindices ,eps) , [8]*ni)
        mby = tntt.kron(mby, zones3 )
        mby2 = tntt.kron(mby2,zones3 )
        #interpolate y
        f_ky = (zkron3(id,Om1,id) @ mps) * ( polsy[0] ) + ( mps * polsy[1] ) + ( zkron3(id,sm1,id) @ mps + mby) * (polsy[2]) + ( zkron3(id,O2,id) @ mps + mby2) * (polsy[3]) 
        f_ky = f_ky.round(eps)

        # y interpolation
        polsi = [tntt.kron( ones, zkron(tntt.TT(qtt_polynomial_cores(My[i], nc)) , onesf) ).round(eps) for i in range(4)]

        #interpolate boundary yz
        mlz = zkron(delta,lz)
        mlz2 = zkron(delta2,lz)
        mlz = tntt.kron(mlz,zones2)
        mlz2 = tntt.kron(mlz2,zones2) 
        byz = tntt.kron(byz,zones2)
        Byz = (zkron(Om1,id) @ byz) *( polsi[0] ) + ( byz *  polsi[1] ) + ( zkron(sm1,id) @ byz + mlz ) * (polsi[2]) +  ( zkron(O2,id) @ byz + mlz2 ) * ( polsi[3])
        Byz = Byz.round(eps)
        #boundary x
        mbx = zkron( deltae, Byz )
        mbx2 = zkron( delta2e, Byz )

        #interpolate x
        f_kxy =  (zkron3(Om1,id,id) @ f_ky) *( polsx[0] ) + ( f_ky *  polsx[1] ) + ( zkron3(sm1,id,id) @ f_ky + mbx) * (polsx[2]) +  ( zkron3(O2,id,id) @ f_ky + mbx2) * ( polsx[3])
        f_kxy = f_kxy.round(eps)

        # interpolate boundary xy
        mly = zkron(delta,ly)
        mly2 = zkron(delta2,ly)
        mly = tntt.kron(mly,zones2)
        mly2 = tntt.kron(mly2,zones2) 


        #x interpolation
        polsi = [tntt.kron( ones, zkron(tntt.TT(qtt_polynomial_cores(Mx[i], nc)) , onesf) ).round(eps) for i in range(4)]

        # x interpolation
        bxy= tntt.kron(bxy,zones2)
        Bxy = (zkron(Om1,id) @ bxy) *( polsi[0] ) + ( bxy *  polsi[1] ) + ( zkron(sm1,id) @ bxy + mly) * (polsi[2]) +  ( zkron(O2,id) @ bxy + mly2) * ( polsi[3])
        Bxy = Bxy.round(eps)

        # x interpolation
        pols = [tntt.TT(qtt_polynomial_cores(Mx[i], nc)) for i in range(4)]
        #1d boundary lx
        Blx = tntt.kron( ( Om10 @ lx) , pols[0] ) + tntt.kron( lx , pols[1] ) +  tntt.kron( sm10 @ lx + corner, pols[2]) +  tntt.kron( O20 @ lx + corner2 ,  pols[3])
        Blx = Blx.round(eps)
        mlx = zkron( Blx, deltae )
        mlx2 = zkron( Blx, delta2e )

        # y interpolation
        polsj = [tntt.kron( ones, zkron( onesf , tntt.TT( qtt_polynomial_cores(My[i], nc)) )).round(eps) for i in range(4)]
        # y interpolation
        BBxy = (zkron(id,Om1) @ Bxy) * ( polsj[0] ) + ( Bxy * polsj[1] ) + ( zkron(id,sm1) @ Bxy + mlx) * (polsj[2]) + ( zkron(id,O2) @ Bxy + mlx2) * (polsj[3]) 
        BBxy = BBxy.round(eps)

        #final boundary xy
        mbz = zkron( BBxy, deltae )
        mbz2 = zkron( BBxy, delta2e )

        #interpolate z
        f_kcs = (zkron3(id,id,Om1) @ f_kxy) * ( polsz[0] ) + ( f_kxy * polsz[1] ) + ( zkron3(id,id,sm1) @ f_kxy + mbz) * (polsz[2]) + ( zkron3(id,id,O2) @ f_kxy + mbz2) * (polsz[3]) 
        f_kcs = f_kcs.round(eps)

    """ 
    #yx interpolation
    mlx = zkron(lx,delta)
    mlx2 = zkron(lx,delta2)
    mlx = tntt.kron(mlx,zones2)
    mlx2 = tntt.kron(mlx2,zones2) 

    # y interpolation
    bxy= tntt.kron(bxy,zones2)
    Bxy = (zkron(id,Om1) @ bxy) * ( polsj[0] ) + ( bxy * polsj[1] ) + ( zkron(id,sm1) @ bxy + mlx) * (polsj[2]) + ( zkron(id,O2) @ bxy + mlx2) * (polsj[3]) 
    Bxy = Bxy.round(eps)
    #1d boundary lx
    Bly = tntt.kron( ( Om10 @ ly) , pols[0] ) + tntt.kron( ly , pols[1] ) +  tntt.kron( sm10 @ ly + corner, pols[2]) +  tntt.kron( O20 @ ly + corner2 ,  pols[3])
    Bly = Bly.round(eps)
    mly = zkron( deltae,Bly)
    mly2 = zkron( delta2e, Bly )

    BBxy = (zkron(Om1,id) @ Bxy) *( polsi[0] ) + ( Bxy *  polsi[1] ) + ( zkron(sm1,id) @ Bxy + mly) * (polsi[2]) +  ( zkron(O2,id) @ Bxy + mly2) * ( polsi[3])
    BBxy = Bxy.round(eps)
    """

    return f_kcs

def skquad3d_i(mps, fscale, f_boundary, eps = 1e-15,epsilon = 0.1,boundary='lineare',p_derivative=[0,0,0]):

    if not isinstance(f_boundary, tuple):
        f_boundary = (f_boundary, None)
        
    if boundary == 'periodic':
        f_boundary = ('periodic', None)

    ni = len(mps.N)
    nc = fscale - ni 
    # Final corrected B-spline matrices (4 samples × 3 monomial terms)
    mk1 = tn.tensor([
        [1/8, -1/2, 1/2],
        [3/4,  0.0, -1.0],
        [1/8,  1/2, 1/2],
        [0.0,  0.0, 0.0]
    ], dtype=tn.float64)
    mk2 = tn.tensor([
        [0.0,  0.0, 0.0],
        [9/8,  -3/2, 1/2],
        [-1/4,  2.0, -1],
        [1/8,  -1/2, 1/2]], dtype=tn.float64)

    id0 = I_qtt(ni)
    sm10 = R_qtt( 2**ni -1, ni)
    sm20 = R_qtt( 2**ni -2, ni)
    smm10 = L_qtt( 1, ni)
    delta = dmps(2**ni -1,ni)
    ones = tntt.ones([1]*ni)
    onesf = tntt.ones([2]*nc)
    deltae = tntt.kron(delta,onesf)

    if boundary == "periodic":
        sm10 = P_qtt( 2**ni -1, ni)
        O20 = P_qtt( 2**ni -2, ni)
        Om10 = P_qtt( 1, ni)

    else:    
        sm10 = R_qtt( 2**ni -1, ni)
        sm20 = R_qtt( 2**ni -2, ni)
        smm10 = L_qtt( 1, ni)
        if boundary == 'lineare':
            Om10 = smm10 + 2*dmpo(0,0,ni) - dmpo(0,1,ni) 
            O20 = sm20 - dmpo(2**ni-1,2**ni-1,ni) 
            delta2 = dmps(2**ni -2,ni) + 2*dmps(2**ni -1,ni)
        elif boundary == 'mirror':
            Om10 = smm10 +  dmpo(0,1,ni) 
            O20 = sm20 + dmpo(2**ni-1,2**ni-1,ni) 
            delta2 = dmps(2**ni -2,ni) 
        elif boundary == 'clamped':
            Om10 = smm10 +  dmpo(0,0,ni) 
            O20 = sm20 
            delta2 = dmps(2**ni -2,ni) + dmps(2**ni -1,ni)
        else:
            Om10 = smm10 + 3*dmpo(0,0,ni) - 3*dmpo(0,1,ni) + dmpo(0,2,ni) 
            O20 = sm20 - 3*dmpo(2**ni-1,2**ni-1,ni) + dmpo(2**ni-1,2**ni-2,ni)
            delta2 = dmps(2**ni -2,ni) + 3*dmps(2**ni -1,ni)
            delta2e = tntt.kron(delta2,onesf)

        delta2e = tntt.kron(delta2,onesf)


    if f_boundary[0] == 'gaussian':
        ob = tntt.ones([2]*ni)
        db1 = zkron(ob,delta)
        db2 = zkron(delta,ob)
        scale = ni
        base_scaling = 2.0 ** (-4.0 / 3.0)
        r = f_boundary[1]
        f11 = 1 + (base_scaling**scale)*epsilon*np.random.randn()
        lx = (1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]) )*(1-delta) + f11*delta
        lx = lx.round(eps)
        ly = (1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]) )*(1-delta) + f11*delta
        ly = ly.round(eps)
        lz = (1 + (base_scaling**scale) * epsilon * tntt.randn([2]*ni, [1]+[r]*(ni-1)+[1]) )*(1-delta) + f11*delta
        lz = lz.round(eps)


        bxy = (1 + (base_scaling**scale) * epsilon * tntt.randn([4]*ni, [1]+[r]*(ni-1)+[1]) )
        bxy = ( bxy*(1-db1-db2) + zkron(delta,ly ) + zkron(lx,delta) ).round(eps)
        bxz = (1 + (base_scaling**scale) * epsilon * tntt.randn([4]*ni, [1]+[r]*(ni-1)+[1]) )
        bxz = (bxz*(1-db1-db2) + zkron(delta,lz) + zkron(lx,delta) ).round(eps)
        byz = (1 + (base_scaling**scale) * epsilon * tntt.randn([4]*ni, [1]+[r]*(ni-1)+[1]))
        byz = (byz*(1-db1-db2) + zkron(delta,lz) + zkron(ly,delta) ).round(eps)

        corner = f11*delta
        corner2 = f11*delta2
    
    elif f_boundary[0] == 'zero':
        f11 = 1
        ly = tntt.ones([2]*ni)
        lz = tntt.ones([2]*ni)
        lx = tntt.ones([2]*ni)
        bxy = tntt.ones([4]*ni)
        bxz = tntt.ones([4]*ni)
        byz = tntt.ones([4]*ni)
        corner = f11*delta
        corner2 = f11*delta2


    elif type(f_boundary[0]) == 'function':
        unif = X_qtt(ni)
        by = tntt.TT( tn.tensor(f_boundary([ unif.full().flatten(), tn.ones(2**(ni))]),dtype=tn.float64), [2]*(ni),eps=eps).to(dtype=tn.float64)
        bx = tntt.TT( tn.tensor(f_boundary([ tn.ones(2**(ni)), unif.full().flatten()]),dtype=tn.float64), [2]*(ni),eps=eps).to(dtype=tn.float64)
        f11 = f_boundary([tn.tensor(1),tn.tensor(1)])
        corner = f11*delta
        corner2 = f11* delta2


    def qtt2pol(i,d=0):
        m1 = d_coeff_mat2(mk1, d)  
        m2 = d_coeff_mat2(mk2, d)  
        phi0 = hs(nc,'1')*tntt.TT(qtt_polynomial_cores(m1[i], nc)) 
        phi1 = hs(nc,'0')*tntt.TT(qtt_polynomial_cores(m2[i], nc)) 
        return (phi0+phi1).round(eps)
    

    polsx = [tntt.kron( ones, zkron3(qtt2pol(i,p_derivative[0]), onesf,onesf) ).round(eps) for i in range(4)]
    polsy = [tntt.kron( ones, zkron3( onesf , qtt2pol(i,p_derivative[1]), onesf )).round(eps) for i in range(4)]
    polsz = [tntt.kron( ones, zkron3( onesf , onesf , qtt2pol(i,p_derivative[2]) )).round(eps) for i in range(4)]
    
    zones = zkron3(onesf, onesf, onesf)
    zones2 = zkron(onesf, onesf)

    oneso = tntt.eye([2]*nc)
    id = tntt.kron(id0,oneso)
    sm1 = tntt.kron(sm10,oneso)
    Om1 = tntt.kron(Om10,oneso)
    O2 = tntt.kron(O20,oneso)

    oneso = tntt.eye([2]*nc)
    id = tntt.kron(id0,oneso)
    sm1 = tntt.kron(sm10,oneso)
    Om1 = tntt.kron(Om10,oneso)
    O2 = tntt.kron(O20,oneso)
    mps = tntt.kron(mps, zones )

    if boundary == 'periodic':

        #interpolate y
        f_ky = (zkron3(id,Om1,id) @ mps) * ( polsy[0] ) + ( mps * polsy[1] ) + ( zkron3(id,sm1,id) @ mps ) * (polsy[2]) + ( zkron3(id,O2,id) @ mps ) * (polsy[3]) 
        f_ky = f_ky.round(eps)

        #interpolate x
        f_kxy =  (zkron3(Om1,id,id) @ f_ky) *( polsx[0] ) + ( f_ky *  polsx[1] ) + ( zkron3(sm1,id,id) @ f_ky ) * (polsx[2]) +  ( zkron3(O2,id,id) @ f_ky ) * ( polsx[3])
        f_kxy = f_kxy.round(eps)

        #interpolate z
        f_kcs = (zkron3(id,id,Om1) @ f_kxy) * ( polsz[0] ) + ( f_kxy * polsz[1] ) + ( zkron3(id,id,sm1) @ f_kxy ) * (polsz[2]) + ( zkron3(id,id,O2) @ f_kxy ) * (polsz[3]) 
        f_kcs = f_kcs.round(eps)

    else:
        mby0 = zkron( delta , bxz ).round(1e-15)    
        mby20 = zkron( delta2 , bxz ).round(1e-15)
        # index y boundary correctly
        nindices = sum( [ [3*i + 1, 3*i, 3*i+2] for i in range(ni) ], [])
        mby = tntt.reshape( tntt.permute(mby0.to_qtt(), nindices ,eps) , [8]*ni)
        mby2 = tntt.reshape( tntt.permute(mby20.to_qtt(), nindices ,eps) , [8]*ni)
        mby = tntt.kron(mby, zones )
        mby2 = tntt.kron(mby2,zones )
        #interpolate y
        f_ky = (zkron3(id,Om1,id) @ mps) * ( polsy[0] ) + ( mps * polsy[1] ) + ( zkron3(id,sm1,id) @ mps + mby) * (polsy[2]) + ( zkron3(id,O2,id) @ mps + mby2) * (polsy[3]) 
        f_ky = f_ky.round(eps)


        polsi = [tntt.kron( ones, zkron(qtt2pol(i,p_derivative[1]), onesf) ).round(eps) for i in range(4)]
        #interpolate boundary yz
        mlz = zkron(delta,lz)
        mlz2 = zkron(delta2,lz)
        mlz = tntt.kron(mlz,zones2)
        mlz2 = tntt.kron(mlz2,zones2) 
        byz = tntt.kron(byz,zones2)
        Byz = (zkron(Om1,id) @ byz) *( polsi[0] ) + ( byz *  polsi[1] ) + ( zkron(sm1,id) @ byz + mlz ) * (polsi[2]) +  ( zkron(O2,id) @ byz + mlz2 ) * ( polsi[3])
        Byz = Byz.round(eps)
        #boundary x
        mbx = zkron( deltae, Byz )
        mbx2 = zkron( delta2e, Byz )

        #interpolate x
        f_kxy =  (zkron3(Om1,id,id) @ f_ky) *( polsx[0] ) + ( f_ky *  polsx[1] ) + ( zkron3(sm1,id,id) @ f_ky + mbx) * (polsx[2]) +  ( zkron3(O2,id,id) @ f_ky + mbx2) * ( polsx[3])
        f_kxy = f_kxy.round(eps)

        # interpolate boundary xy
        mly = zkron(delta,ly)
        mly2 = zkron(delta2,ly)
        mly = tntt.kron(mly,zones2)
        mly2 = tntt.kron(mly2,zones2) 

        polsi = [tntt.kron( ones, zkron(qtt2pol(i,p_derivative[0]), onesf) ).round(eps) for i in range(4)]
        # x interpolation
        bxy= tntt.kron(bxy,zones2)
        Bxy = (zkron(Om1,id) @ bxy) *( polsi[0] ) + ( bxy *  polsi[1] ) + ( zkron(sm1,id) @ bxy + mly) * (polsi[2]) +  ( zkron(O2,id) @ bxy + mly2) * ( polsi[3])
        Bxy = Bxy.round(eps)

        pols = [qtt2pol(i,p_derivative[0]) for i in range(4)]

        #1d boundary lx
        Blx = tntt.kron( ( Om10 @ lx) , pols[0] ) + tntt.kron( lx , pols[1] ) +  tntt.kron( sm10 @ lx + corner, pols[2]) +  tntt.kron( O20 @ lx + corner2 ,  pols[3])
        Blx = Blx.round(eps)
        mlx = zkron( Blx, deltae )
        mlx2 = zkron( Blx, delta2e )

        polsj = [tntt.kron( ones, zkron( onesf , qtt2pol(i,p_derivative[1]) )).round(eps) for i in range(4)]
        # x interpolation
        BBxy = (zkron(id,Om1) @ Bxy) * ( polsj[0] ) + ( Bxy * polsj[1] ) + ( zkron(id,sm1) @ Bxy + mlx) * (polsj[2]) + ( zkron(id,O2) @ Bxy + mlx2) * (polsj[3]) 
        BBxy = BBxy.round(eps)

        #final boundary xy
        mbz = zkron( BBxy, deltae )
        mbz2 = zkron( BBxy, delta2e )

        #interpolate z
        f_kcs = (zkron3(id,id,Om1) @ f_kxy) * ( polsz[0] ) + ( f_kxy * polsz[1] ) + ( zkron3(id,id,sm1) @ f_kxy + mbz) * (polsz[2]) + ( zkron3(id,id,O2) @ f_kxy + mbz2) * (polsz[3]) 
        f_kcs = f_kcs.round(eps)


    return f_kcs


def gen_noisy_mps(Nscales,nrank,pdim=8,cscale=2,var=1):
    noises = []
    
    for scale in range(cscale,Nscales):
        noises.append(tntt.randn([pdim]*scale,[1]+[nrank]*(scale-1)+[1],var=var)) 
    return noises

def gen_TT_cascade_3d(Nscales=10, nrank=10, levels=None, seed=None,epsilon=0.1 , method = 'skc', fnoise = None, eps=1e-10,var=1,boundary='periodic',order=1, field='stream'):

    if levels is None:
        levels = Nscales
    if seed is not None:
        tn.manual_seed(seed)
    if fnoise == None:
        fnoise = 'gaussian'

    # Initialize the stream function uniformly.
    noisex = gen_noisy_mps(levels,nrank,var=var,cscale=2)
    noisey = gen_noisy_mps(levels,nrank,var=var,cscale=2)
    noisez = gen_noisy_mps(levels,nrank,var=var,cscale=2)

    if field == 'stream':
        Ax = 0
        Ay = 0
        Az = 0
        base_scaling = 2.0 ** (-4.0 / 3.0)
        for i in range(len(noisex)):
            scale = i + 2
            am = (base_scaling**scale) * epsilon 
            # Interpolate to full resolution using linear interpolation.
            if method =='linear':
                raise Exception('Not implemented')

            # Interpolate to full resolution using cuadratic interpolation.
            elif method == 'cuadratic':
                raise Exception('Not implemented')

            # Interpolate to full resolution using splines interpolation

            elif method == 'skc':
                smooth_mpsx =  am * skcubic3d_i(noisex[i],Nscales, fnoise, eps=eps, epsilon=epsilon, order=order, boundary=boundary)
                smooth_mpsy = am * skcubic3d_i(noisey[i],Nscales, fnoise, eps=eps, epsilon=epsilon, order=order, boundary=boundary)
                smooth_mpsz = am * skcubic3d_i(noisez[i],Nscales, fnoise, eps=eps, epsilon=epsilon, order=order, boundary=boundary)
            
            elif method == 'skq':
                smooth_mpsx = am * skquad3d_i(noisex[i],Nscales, fnoise, eps=eps, epsilon=epsilon,boundary=boundary)
                smooth_mpsy = am * skquad3d_i(noisey[i],Nscales, fnoise, eps=eps, epsilon=epsilon,boundary=boundary)
                smooth_mpsz = am * skquad3d_i(noisez[i],Nscales, fnoise, eps=eps, epsilon=epsilon,boundary=boundary)

            Ax += smooth_mpsx
            Ax = Ax.round(eps)

            Ay += smooth_mpsy
            Ay = Ay.round(eps)

            Az += smooth_mpsz
            Az = Az.round(eps)

        return Az, Ay, Az

    elif field == 'velocity':
        base_scaling = 2.0 ** (-1.0/3.0)
        #pyAx = 0
        #pzAx = 0
        #pxAy = 0
        #pzAy = 0
        #pxAz = 0
        #pyAz = 0
        vx = 0 #epsilon* (base_scaling/2)**Nscales * tntt.randn([8]*Nscales,[1]+[nrank]*(Nscales-1)+[1],var=var)
        vy = 0 #epsilon* (base_scaling/2)**Nscales * tntt.randn([8]*Nscales,[1]+[nrank]*(Nscales-1)+[1],var=var)
        vz = 0 #epsilon* (base_scaling/2)**Nscales * tntt.randn([8]*Nscales,[1]+[nrank]*(Nscales-1)+[1],var=var)
        for i in range(len(noisex)):
            scale = i + 2
            am = (base_scaling**scale) * epsilon 
            # Interpolate to full resolution using linear interpolation.
            if method =='linear':
                raise Exception('Not implemented')

            # Interpolate to full resolution using cuadratic interpolation.
            elif method == 'cuadratic':
                raise Exception('Not implemented')

            # Interpolate to full resolution using splines interpolation

            elif method == 'skc':
                pyAx =  skcubic3d_i(am *noisex[i],Nscales, fnoise, eps=eps, epsilon=epsilon, order=order, boundary=boundary, p_derivative=[0,1,0])
                pzAx =  skcubic3d_i(am *noisex[i],Nscales, fnoise, eps=eps, epsilon=epsilon, order=order, boundary=boundary, p_derivative=[0,0,1])

                pxAy =  skcubic3d_i(am *noisey[i],Nscales, fnoise, eps=eps, epsilon=epsilon, order=order, boundary=boundary, p_derivative=[1,0,0])
                pzAy =  skcubic3d_i(am *noisey[i],Nscales, fnoise, eps=eps, epsilon=epsilon, order=order, boundary=boundary, p_derivative=[0,0,1])

                pxAz =  skcubic3d_i(am *noisez[i],Nscales, fnoise, eps=eps, epsilon=epsilon, order=order, boundary=boundary, p_derivative=[1,0,0])
                pyAz =  skcubic3d_i(am *noisez[i],Nscales, fnoise, eps=eps, epsilon=epsilon, order=order, boundary=boundary, p_derivative=[0,1,0])
            elif method == 'skq':
                pyAx =   skquad3d_i(am *noisex[i],Nscales, fnoise, eps=eps, epsilon=epsilon, boundary=boundary, p_derivative=[0,1,0])
                pzAx =   skquad3d_i(am *noisex[i],Nscales, fnoise, eps=eps, epsilon=epsilon, boundary=boundary, p_derivative=[0,0,1])

                pxAy =  skquad3d_i(am *noisey[i],Nscales, fnoise, eps=eps, epsilon=epsilon, boundary=boundary, p_derivative=[1,0,0])
                pzAy =  skquad3d_i(am *noisey[i],Nscales, fnoise, eps=eps, epsilon=epsilon, boundary=boundary, p_derivative=[0,0,1])

                pxAz =  skquad3d_i(am *noisez[i],Nscales, fnoise, eps=eps, epsilon=epsilon, boundary=boundary, p_derivative=[1,0,0])
                pyAz =  skquad3d_i(am *noisez[i],Nscales, fnoise, eps=eps, epsilon=epsilon, boundary=boundary, p_derivative=[0,1,0])


            vx += pyAz - pzAy
            vy += (-1)*pxAz + pzAx
            vz += pxAy - pyAx

        vy = vy.round(eps)
        vx = vx.round(eps)
        vz = vz.round(eps)

        return vx, vy, vz
    else:
        raise Exception('Field not implemented')

@nb.njit(parallel=True)
def compute_velocity_from_vector_potential_p(Ax, Ay, Az, L):
    N = Ax.shape[0]
    inv2dx = N / (2.0 * L)  # = 1/(2*dx)
    u = np.empty_like(Ax)
    v = np.empty_like(Ax)
    w = np.empty_like(Ax)

    for i in nb.prange(N):
        ip = (i + 1) % N
        im = (i - 1) % N
        for j in range(N):
            jp = (j + 1) % N
            jm = (j - 1) % N
            for k in range(N):
                kp = (k + 1) % N
                km = (k - 1) % N

                u[i, j, k] = ((Az[i, jp, k] - Az[i, jm, k])
                             - (Ay[i, j, kp] - Ay[i, j, km])) * inv2dx

                v[i, j, k] = ((Ax[i, j, kp] - Ax[i, j, km])
                             - (Az[ip, j, k] - Az[im, j, k])) * inv2dx

                w[i, j, k] = ((Ay[ip, j, k] - Ay[im, j, k])
                             - (Ax[i, jp, k] - Ax[i, jm, k])) * inv2dx

    return u, v, w

@nb.njit(parallel=True)
def spectrum_binner(kmag, energy, bins):
    NB = bins.size - 1
    tot = np.zeros(NB, dtype=energy.dtype)
    # Accumulate energy into each bin
    for i in nb.prange(kmag.size):
        kv = kmag[i]
        # simple binary search for bin index
        lo, hi = 0, NB
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if kv < bins[mid]:
                hi = mid
            else:
                lo = mid
        b = lo
        if 0 <= b < NB:
            tot[b] += energy[i]
    # compute centers and normalize
    centers = np.empty(NB, dtype=bins.dtype)
    E_k     = np.empty(NB, dtype=energy.dtype)
    for b in range(NB):
        centers[b] = 0.5 * (bins[b] + bins[b+1])
        E_k[b]     = tot[b] / (bins[b+1] - bins[b])
    return centers, E_k

# 2) Flatness computation
@nb.njit(parallel=True)
def compute_flatness(u, max_sep, L):
    N = u.shape[0]
    dx = L / N
    seps = np.empty(max_sep, dtype=np.float64)
    flats = np.empty(max_sep, dtype=np.float64)
    for dr in nb.prange(1, max_sep+1):
        seps[dr-1] = dr * dx
        diff = u[dr:, :, :] - u[:N-dr, :, :]
        # reduction in Numba:
        S2 = 0.0
        S4 = 0.0
        cnt = diff.size
        for idx in range(cnt):
            d = diff.flat[idx]
            S2 += d*d
            S4 += d*d*d*d
        S2 /= cnt
        S4 /= cnt
        flats[dr-1] = S4 / (S2*S2)
    return seps, flats

@nb.njit(parallel=True)
def compute_flatness_p(u, max_sep, L):
    N = u.shape[0]
    dx = L / N
    seps  = np.empty(max_sep, dtype=np.float64)
    flats = np.empty(max_sep, dtype=np.float64)
    cnt = N * N * N
    for dr in nb.prange(1, max_sep+1):
        seps[dr-1] = dr * dx
        S2 = 0.0
        S4 = 0.0
        
        # loop over every (i,j,k), wrapping i+dr mod N
        for i in range(N):
            ip = (i + dr) % N
            for j in range(N):
                for k in range(N):
                    d = u[ip, j, k] - u[i, j, k]
                    S2 += d*d
                    S4 += d*d*d*d

        S2 /= cnt
        S4 /= cnt
        flats[dr-1] = S4 / (S2 * S2)

    return seps, flats


def qtt_I_1D(mps, fscale,f_boundary, eps = 1e-15, order = 1, p_derivative = 0,boundary = 'lineare', boundary_correction='quadratic'):
    """Construct a cubic-kernel QTT and its local-coordinate derivatives.

    For Keys' cubic (order=1, a=-1/2) and the unfiltered cubic B-spline
    (order=2), boundary='periodic_corrected' builds a periodic interior and
    replaces the three cells affected by circular wrapping. boundary_correction
    selects the replacement closure (quadratic by default, matching the original
    benchmark). Keys' corrected kernel currently uses the quadratic closure;
    cubic/quartic closures are also available for the B-spline.
    Construction and replacement operate entirely on TT cores.
    """

    
    ni = len(mps.N)
    nc = fscale - ni 

    if boundary == 'periodic_corrected':
        if order not in (1, 2):
            raise ValueError('periodic_corrected requires order=1 or order=2')
        if nc < 1:
            raise ValueError('fscale must be larger than the coarse QTT scale')
        if boundary_correction not in (
                'quadratic', 'cubic', 'quartic', 'optimized', 'linear',
                'lineare', 'mirror', 'clamped'):
            raise ValueError('unsupported boundary_correction')
        if order == 1 and boundary_correction != 'quadratic':
            raise ValueError("Keys' periodic correction requires a quadratic closure")
        periodic = qtt_I_1D(
            mps, fscale, f_boundary, eps=eps, order=order,
            p_derivative=p_derivative, boundary='periodic')
        replacement = qtt_I_1D(
            mps, fscale, f_boundary, eps=eps, order=order,
            p_derivative=p_derivative, boundary=boundary_correction)
        n = 2**ni
        boundary_cells = sorted({0, n-2, n-1})
        boundary_coarse = dmps(boundary_cells[0], ni)
        for cell in boundary_cells[1:]:
            boundary_coarse = boundary_coarse + dmps(cell, ni)
        boundary_mask = tntt.kron(
            boundary_coarse, tntt.ones([2]*nc)).round(eps)
        interior_mask = (tntt.ones([2]*fscale) - boundary_mask).round(eps)
        return (
            periodic*interior_mask + replacement*boundary_mask).round(eps)

    if boundary == 'periodic_optimized':
        if order != 2:
            raise ValueError(
                "periodic_optimized is defined for the unfiltered order=2 kernel")
        n = 2**ni
        periodic = qtt_I_1D(
            mps, fscale, f_boundary, eps=eps, order=order,
            p_derivative=p_derivative, boundary='periodic')
        optimized = qtt_I_1D(
            mps, fscale, f_boundary, eps=eps, order=order,
            p_derivative=p_derivative, boundary='optimized')
        boundary_cells = (0, n-2, n-1)
        boundary_coarse = dmps(boundary_cells[0], ni)
        for cell in boundary_cells[1:]:
            boundary_coarse = boundary_coarse + dmps(cell, ni)
        boundary_mask = tntt.kron(
            boundary_coarse, tntt.ones([2]*nc)).round(eps)
        interior_mask = (tntt.ones([2]*fscale) - boundary_mask).round(eps)
        return (
            periodic*interior_mask + optimized*boundary_mask).round(eps)

    sm10 = R_qtt( 2**ni -1, ni)
    sm20 = R_qtt( 2**ni -2, ni)
    smm10 = L_qtt( 1, ni)
    delta = dmps(2**ni -1,ni)

    if order == 1:
        # Build Kernel interpolant
        Mkc = tn.tensor([
            [0, 2, 0, 0],
            [-1, 0, 1, 0],
            [2, -5, 4, -1],
            [-1, 3, -3, 1]
        ], dtype=tn.float64) /2

        Mkct = Mkc.t()

        Om10 = smm10 + 3*dmpo(0,0,ni) - 3*dmpo(0,1,ni) + dmpo(0,2,ni) 
        O20 = sm20 - 3*dmpo(2**ni-1,2**ni-1,ni) + dmpo(2**ni-1,2**ni-2,ni)
        delta2 = dmps(2**ni -2,ni) + 3*dmps(2**ni -1,ni)

    elif order == 2:

        Mkct = tn.tensor([
            [1, -3, 3, -1],
            [4, 0, -6, 3],
            [1, 3, 3, -3],
            [0,0, 0, 1]
        ], dtype=tn.float64) /6

        Om10 = smm10 + 3*dmpo(0,0,ni) - 3*dmpo(0,1,ni) + dmpo(0,2,ni) 
        O20 = sm20 - 3*dmpo(2**ni-1,2**ni-1,ni) + dmpo(2**ni-1,2**ni-2,ni)
        delta2 = dmps(2**ni -2,ni) + 3*dmps(2**ni -1,ni)

    
        if boundary == 'quadratic':
            # Keep the three-point quadratic extrapolation initialized above.
            pass
        elif boundary == 'optimized':
            if 2**ni < 6:
                raise ValueError(
                    'optimized extrapolation requires at least six coarse samples')
            # Six-sample closure optimized for the unfiltered cubic B-spline.
            Om10 = (smm10
                    + (151*dmpo(0, 0, ni) - 215*dmpo(0, 1, ni)
                       + 70*dmpo(0, 2, ni) + 110*dmpo(0, 3, ni)
                       - 109*dmpo(0, 4, ni) + 29*dmpo(0, 5, ni))/36.0)
            O20 = (sm20
                   + (-215*dmpo(2**ni-1, 2**ni-1, ni)
                      + 70*dmpo(2**ni-1, 2**ni-2, ni)
                      + 110*dmpo(2**ni-1, 2**ni-3, ni)
                      - 109*dmpo(2**ni-1, 2**ni-4, ni)
                      + 29*dmpo(2**ni-1, 2**ni-5, ni))/36.0)
            delta2 = (dmps(2**ni-2, ni)
                      + (151.0/36.0)*dmps(2**ni-1, ni))
        elif boundary == 'periodic':
            # Circular closure for the four taps f[i-1], ..., f[i+2].
            Om10 = smm10 + dmpo(0, 2**ni-1, ni)
            sm10 = sm10 + dmpo(2**ni-1, 0, ni)
            O20 = (sm20 + dmpo(2**ni-2, 0, ni)
                   + dmpo(2**ni-1, 1, ni))
            delta = 0.0 * delta
            delta2 = 0.0 * dmps(2**ni-1, ni)
        elif boundary == 'cubic':
            Om10 = (smm10 + 4*dmpo(0, 0, ni) - 6*dmpo(0, 1, ni)
                    + 4*dmpo(0, 2, ni) - dmpo(0, 3, ni))
            O20 = (sm20 - 6*dmpo(2**ni-1, 2**ni-1, ni)
                   + 4*dmpo(2**ni-1, 2**ni-2, ni)
                   - dmpo(2**ni-1, 2**ni-3, ni))
            delta2 = dmps(2**ni-2, ni) + 4*dmps(2**ni-1, ni)
        elif boundary == 'quartic':
            if 2**ni < 5:
                raise ValueError(
                    'quartic extrapolation requires at least five coarse samples')
            Om10 = (smm10 + 5*dmpo(0, 0, ni) - 10*dmpo(0, 1, ni)
                    + 10*dmpo(0, 2, ni) - 5*dmpo(0, 3, ni)
                    + dmpo(0, 4, ni))
            O20 = (sm20 - 10*dmpo(2**ni-1, 2**ni-1, ni)
                   + 10*dmpo(2**ni-1, 2**ni-2, ni)
                   - 5*dmpo(2**ni-1, 2**ni-3, ni)
                   + dmpo(2**ni-1, 2**ni-4, ni))
            delta2 = dmps(2**ni-2, ni) + 5*dmps(2**ni-1, ni)
        elif boundary in ('linear', 'lineare'):
            Om10 = smm10 + 2*dmpo(0,0,ni) - dmpo(0,1,ni) 
            O20 = sm20 - dmpo(2**ni-1,2**ni-1,ni) 
            delta2 = dmps(2**ni -2,ni) + 2*dmps(2**ni -1,ni)
        elif boundary == 'mirror':
            Om10 = smm10 +  dmpo(0,1,ni) 
            O20 = sm20 + dmpo(2**ni-1,2**ni-1,ni) 
            delta2 = dmps(2**ni -2,ni) 
        elif boundary == 'clamped':
            Om10 = smm10 +  dmpo(0,0,ni) 
            O20 = sm20 
            delta2 = dmps(2**ni -2,ni) + dmps(2**ni -1,ni)
    

    if order == 1 and boundary == 'periodic':
        # Keys' kernel has the same four offsets as the unfiltered B-spline.
        Om10 = smm10 + dmpo(0, 2**ni-1, ni)
        sm10 = sm10 + dmpo(2**ni-1, 0, ni)
        O20 = (sm20 + dmpo(2**ni-2, 0, ni)
               + dmpo(2**ni-1, 1, ni))
        delta = 0.0 * delta
        delta2 = 0.0 * dmps(2**ni-1, ni)

    corner = f_boundary*delta
    corner2 = f_boundary*delta2

    M = d_coeff_mat(Mkct, p_derivative) 
    pols = [tntt.TT(qtt_polynomial_cores(M[i], nc)) for i in range(4)]

    f_kcs = tntt.kron( ( Om10 @ mps) , pols[0] ) + tntt.kron( mps , pols[1] ) +  tntt.kron( sm10 @ mps + corner, pols[2]) +  tntt.kron( O20 @ mps + corner2 ,  pols[3])
    f_kcs = f_kcs.round(eps)

    return f_kcs


def qtt_I_1D_6tap(mps, fscale, f_boundary, eps=1e-15,
                   p_derivative=0, boundary='cubic'):
    """Interpolate a 1D QTT with the symmetric compact six-tap kernel.

    For ``x/h = i + u`` with ``0 <= u < 1``, the six polynomial weights
    multiply the samples ``f[i-2], ..., f[i+3]``.  The kernel is

    .. math::

        K(t) = \begin{cases}
        (15 - 27t^2 + 14t^3)/18, & 0 \leq t < 1,\\
        (69 - 117t + 63t^2 - 11t^3)/36, & 1 \leq t < 2,\\
        -(3-t)^3/36, & 2 \leq t < 3,\\
        0, & t \geq 3.
        \end{cases}

    The returned derivatives are with respect to the local cell coordinate
    ``u``.  As for :func:`qtt_I_1D`, multiply derivative order ``q`` by
    ``(2**len(mps.N))**q`` to obtain derivatives with respect to ``x`` on
    ``[0, 1]``.

    Args:
        mps: Coarse QTT samples on ``[0, 1)``.
        fscale: Number of QTT modes at the target resolution.
        f_boundary: Function value at the right endpoint ``x=1``.
        eps: TT rounding tolerance.
        p_derivative: Polynomial derivative order (0, 1, or 2).
        boundary: ``'cubic'`` (default), ``'quartic'``, ``'optimized'``, or
            ``'linear'`` ghost extrapolation; ``'periodic'`` applies circular
            wrapping and ignores ``f_boundary``. ``'periodic_corrected'`` and
            ``'periodic_optimized'`` use a periodic interior and replace its
            five affected boundary cells with the cubic or optimized closure.
    """
    ni = len(mps.N)
    nc = fscale - ni
    n = 2**ni
    if nc < 1:
        raise ValueError('fscale must be larger than the coarse QTT scale')
    if ni < 2:
        raise ValueError('the six-tap kernel requires at least four coarse samples')
    if p_derivative not in (0, 1, 2):
        raise ValueError('p_derivative must be 0, 1, or 2')
    if boundary == 'lineare':
        boundary = 'linear'
    if boundary not in (
            'cubic', 'quartic', 'optimized', 'linear', 'periodic',
            'periodic_corrected', 'periodic_optimized'):
        raise ValueError(
            "boundary must be 'cubic', 'quartic', 'optimized', 'linear', "
            "'periodic', 'periodic_corrected', or 'periodic_optimized'")
    if boundary == 'quartic' and n < 5:
        raise ValueError('quartic extrapolation requires at least five coarse samples')
    if boundary == 'optimized' and n < 6:
        raise ValueError('optimized extrapolation requires at least six coarse samples')

    if boundary in ('periodic_corrected', 'periodic_optimized'):
        periodic = qtt_I_1D_6tap(
            mps, fscale, f_boundary, eps=eps,
            p_derivative=p_derivative, boundary='periodic')
        closure_name = ('cubic' if boundary == 'periodic_corrected'
                        else 'optimized')
        closure = qtt_I_1D_6tap(
            mps, fscale, f_boundary, eps=eps,
            p_derivative=p_derivative, boundary=closure_name)

        # Only these coarse cells refer to wrapped/ghost samples for offsets
        # -2, ..., +3.  Select rather than subtract the seam contribution so
        # the large periodic jump never cancels against a boundary correction.
        boundary_cells = sorted({0, 1, n-3, n-2, n-1})
        boundary_coarse = dmps(boundary_cells[0], ni)
        for cell in boundary_cells[1:]:
            boundary_coarse = boundary_coarse + dmps(cell, ni)
        boundary_mask = tntt.kron(
            boundary_coarse, tntt.ones([2]*nc)).round(eps)
        interior_mask = (
            tntt.ones([2]*fscale) - boundary_mask).round(eps)
        return (
            periodic*interior_mask + closure*boundary_mask).round(eps)

    # Shifted weights for offsets -2, -1, 0, 1, 2, 3.  Each row stores
    # coefficients in ascending monomial order [1, u, u^2, u^3].
    shifted_coefficients = tn.tensor([
        [-1,   3,  -3,   1],
        [ 4, -24,  30, -11],
        [30,   0, -54,  28],
        [ 4,  24,  30, -28],
        [-1,  -3,  -3,  11],
        [ 0,   0,   0,  -1],
    ], dtype=tn.float64) / 36.0

    left1 = L_qtt(1, ni)
    left2 = L_qtt(2, ni)
    right1 = R_qtt(n - 1, ni)
    right2 = R_qtt(n - 2, ni)
    right3 = R_qtt(n - 3, ni)

    if boundary == 'periodic':
        # Circular shifts require no extrapolated values or endpoint sample.
        op_m1 = left1 + dmpo(0, n-1, ni)
        op_m2 = (left2 + dmpo(0, n-2, ni) + dmpo(1, n-1, ni))
        op_p1 = right1 + dmpo(n-1, 0, ni)
        op_p2 = (right2 + dmpo(n-2, 0, ni) + dmpo(n-1, 1, ni))
        op_p3 = (right3 + dmpo(n-3, 0, ni) + dmpo(n-2, 1, ni)
                 + dmpo(n-1, 2, ni))
        tap_values = [
            op_m2 @ mps,
            op_m1 @ mps,
            mps,
            op_p1 @ mps,
            op_p2 @ mps,
            op_p3 @ mps,
        ]
    elif boundary == 'optimized':
        # Six-sample closures optimized for this filtered cubic kernel.
        # Row zero needs f[-2], row one needs f[-1]; reverse at the right.
        op_m1 = (left1
                 + (21*dmpo(0, 0, ni) - 30*dmpo(0, 1, ni)
                    + 10*dmpo(0, 2, ni) + 15*dmpo(0, 3, ni)
                    - 15*dmpo(0, 4, ni) + 4*dmpo(0, 5, ni))/5.0)
        op_m2 = (left2
                 + (34*dmpo(0, 0, ni) - 65*dmpo(0, 1, ni)
                    + 25*dmpo(0, 2, ni) + 38*dmpo(0, 3, ni)
                    - 40*dmpo(0, 4, ni) + 11*dmpo(0, 5, ni))/3.0
                 + (21*dmpo(1, 0, ni) - 30*dmpo(1, 1, ni)
                    + 10*dmpo(1, 2, ni) + 15*dmpo(1, 3, ni)
                    - 15*dmpo(1, 4, ni) + 4*dmpo(1, 5, ni))/5.0)

        op_p2 = (right2
                 - 6*dmpo(n-1, n-1, ni) + 2*dmpo(n-1, n-2, ni)
                 + 3*dmpo(n-1, n-3, ni) - 3*dmpo(n-1, n-4, ni)
                 + (4.0/5.0)*dmpo(n-1, n-5, ni))
        boundary_p2 = f_boundary * (
            dmps(n-2, ni) + (21.0/5.0)*dmps(n-1, ni))

        op_p3 = (right3
                 - 6*dmpo(n-2, n-1, ni) + 2*dmpo(n-2, n-2, ni)
                 + 3*dmpo(n-2, n-3, ni) - 3*dmpo(n-2, n-4, ni)
                 + (4.0/5.0)*dmpo(n-2, n-5, ni)
                 - (65.0/3.0)*dmpo(n-1, n-1, ni)
                 + (25.0/3.0)*dmpo(n-1, n-2, ni)
                 + (38.0/3.0)*dmpo(n-1, n-3, ni)
                 - (40.0/3.0)*dmpo(n-1, n-4, ni)
                 + (11.0/3.0)*dmpo(n-1, n-5, ni))
        boundary_p3 = f_boundary * (
            dmps(n-3, ni) + (21.0/5.0)*dmps(n-2, ni)
            + (34.0/3.0)*dmps(n-1, ni))
    elif boundary == 'quartic':
        # Degree-four extrapolation from f[0:5].
        # Row zero needs f[-2], while row one needs f[-1].
        op_m1 = (left1 + 5*dmpo(0, 0, ni) - 10*dmpo(0, 1, ni)
                 + 10*dmpo(0, 2, ni) - 5*dmpo(0, 3, ni)
                 + dmpo(0, 4, ni))
        op_m2 = (left2
                 + 15*dmpo(0, 0, ni) - 40*dmpo(0, 1, ni)
                 + 45*dmpo(0, 2, ni) - 24*dmpo(0, 3, ni)
                 + 5*dmpo(0, 4, ni)
                 + 5*dmpo(1, 0, ni) - 10*dmpo(1, 1, ni)
                 + 10*dmpo(1, 2, ni) - 5*dmpo(1, 3, ni)
                 + dmpo(1, 4, ni))

        # Reverse the five-point closure at the right endpoint.  The supplied
        # f_boundary is f[n], which is not stored in the coarse QTT.
        op_p2 = (right2
                 - 10*dmpo(n-1, n-1, ni) + 10*dmpo(n-1, n-2, ni)
                 - 5*dmpo(n-1, n-3, ni) + dmpo(n-1, n-4, ni))
        boundary_p2 = f_boundary * (dmps(n-2, ni) + 5*dmps(n-1, ni))

        op_p3 = (right3
                 - 10*dmpo(n-2, n-1, ni) + 10*dmpo(n-2, n-2, ni)
                 - 5*dmpo(n-2, n-3, ni) + dmpo(n-2, n-4, ni)
                 - 40*dmpo(n-1, n-1, ni) + 45*dmpo(n-1, n-2, ni)
                 - 24*dmpo(n-1, n-3, ni) + 5*dmpo(n-1, n-4, ni))
        boundary_p3 = f_boundary * (
            dmps(n-3, ni) + 5*dmps(n-2, ni) + 15*dmps(n-1, ni))
    elif boundary == 'cubic':
        # Cubic extrapolation from f[0:4] gives f[-1] and f[-2].
        op_m1 = (left1 + 4*dmpo(0, 0, ni) - 6*dmpo(0, 1, ni)
                 + 4*dmpo(0, 2, ni) - dmpo(0, 3, ni))
        op_m2 = (left2
                 + 10*dmpo(0, 0, ni) - 20*dmpo(0, 1, ni)
                 + 15*dmpo(0, 2, ni) - 4*dmpo(0, 3, ni)
                 + 4*dmpo(1, 0, ni) - 6*dmpo(1, 1, ni)
                 + 4*dmpo(1, 2, ni) - dmpo(1, 3, ni))

        # At the right boundary f[n] is supplied explicitly.  Extrapolate
        # f[n+1] and f[n+2] from f[n-3:n+1].
        op_p2 = (right2
                 - 6*dmpo(n-1, n-1, ni) + 4*dmpo(n-1, n-2, ni)
                 - dmpo(n-1, n-3, ni))
        boundary_p2 = f_boundary * (dmps(n-2, ni) + 4*dmps(n-1, ni))

        op_p3 = (right3
                 - 6*dmpo(n-2, n-1, ni) + 4*dmpo(n-2, n-2, ni)
                 - dmpo(n-2, n-3, ni)
                 - 20*dmpo(n-1, n-1, ni) + 15*dmpo(n-1, n-2, ni)
                 - 4*dmpo(n-1, n-3, ni))
        boundary_p3 = f_boundary * (
            dmps(n-3, ni) + 4*dmps(n-2, ni) + 10*dmps(n-1, ni))
    else:
        # Linear ghost points preserve constants and affine functions.
        op_m1 = left1 + 2*dmpo(0, 0, ni) - dmpo(0, 1, ni)
        op_m2 = (left2 + 3*dmpo(0, 0, ni) - 2*dmpo(0, 1, ni)
                 + 2*dmpo(1, 0, ni) - dmpo(1, 1, ni))
        op_p2 = right2 - dmpo(n-1, n-1, ni)
        boundary_p2 = f_boundary * (dmps(n-2, ni) + 2*dmps(n-1, ni))
        op_p3 = (right3 - dmpo(n-2, n-1, ni)
                 - 2*dmpo(n-1, n-1, ni))
        boundary_p3 = f_boundary * (
            dmps(n-3, ni) + 2*dmps(n-2, ni) + 3*dmps(n-1, ni))

    if boundary != 'periodic':
        tap_values = [
            op_m2 @ mps,
            op_m1 @ mps,
            mps,
            right1 @ mps + f_boundary*dmps(n-1, ni),
            op_p2 @ mps + boundary_p2,
            op_p3 @ mps + boundary_p3,
        ]

    derivative_coefficients = d_coeff_mat(
        shifted_coefficients, p_derivative)
    polynomials = [
        tntt.TT(qtt_polynomial_cores(row, nc))
        for row in derivative_coefficients
    ]

    interpolant = tntt.kron(tap_values[0], polynomials[0])
    for tap, polynomial in zip(tap_values[1:], polynomials[1:]):
        interpolant = interpolant + tntt.kron(tap, polynomial)
    return interpolant.round(eps)


def qtt_I_1D_prepare(mps, fscale, f_boundary, kernel='keys',
                     boundary='quadratic'):
    """Apply all kernel shift MPOs to one supplied coarse QTT.

    Keys C1 cubic and unfiltered B3 use offsets -1, 0, 1, 2 with quadratic
    ghosts.  Six-tap K uses offsets -2, -1, 0, 1, 2, 3 with cubic ghosts.
    ``periodic_corrected`` is an alias for the corresponding ghost closure:
    these MPOs already agree with the periodic shifts on interior cells.

    This function neither rounds the individual shifts nor decomposes dense
    values.  ``qtt_I_1D_round_coarse`` forms their labeled direct sum and rounds
    that entire coarse block once, independently of all polynomial tails.
    """
    if kernel not in ('keys', 'bspline', 'six_tap'):
        raise ValueError("kernel must be 'keys', 'bspline', or 'six_tap'")
    closure = 'cubic' if kernel == 'six_tap' else 'quadratic'
    if boundary not in (closure, 'periodic_corrected'):
        raise ValueError(f"{kernel} requires boundary='{closure}'")
    ni = len(mps.N)
    nc = fscale - ni
    n = 2**ni
    if nc < 1:
        raise ValueError('fscale must be larger than the coarse QTT scale')
    if ni < 2 or mps.N != [2]*ni or mps.is_ttm:
        raise ValueError('mps must be a coarse QTT vector with >= 2 binary modes')

    left1 = L_qtt(1, ni)
    right1 = R_qtt(n - 1, ni)
    right2 = R_qtt(n - 2, ni)

    if kernel in ('keys', 'bspline'):
        # f[-1] = 3 f[0] - 3 f[1] + f[2].  At the right endpoint f[n]
        # is supplied, so f[n+1] = 3 f[n] - 3 f[n-1] + f[n-2].
        quadratic_m1 = (left1 + 3*dmpo(0, 0, ni) - 3*dmpo(0, 1, ni)
                        + dmpo(0, 2, ni))
        quadratic_p2 = (right2 - 3*dmpo(n-1, n-1, ni)
                        + dmpo(n-1, n-2, ni))
        taps = (
            quadratic_m1 @ mps,
            mps,
            right1 @ mps + f_boundary*dmps(n-1, ni),
            quadratic_p2 @ mps + f_boundary*(
                dmps(n-2, ni) + 3*dmps(n-1, ni)),
        )
        return {
            'kernel': kernel,
            'boundary': closure,
            'nc': nc,
            'fscale': fscale,
            'taps': taps,
            'label_count': 4,
            'coarse_rounded': False,
        }

    left2 = L_qtt(2, ni)
    right3 = R_qtt(n - 3, ni)

    # Cubic ghost extrapolation for the five boundary cells affected by the
    # circular shifts.  These are identical to qtt_I_1D_6tap(..., 'cubic').
    cubic_m1 = (left1 + 4*dmpo(0, 0, ni) - 6*dmpo(0, 1, ni)
                + 4*dmpo(0, 2, ni) - dmpo(0, 3, ni))
    cubic_m2 = (left2
                + 10*dmpo(0, 0, ni) - 20*dmpo(0, 1, ni)
                + 15*dmpo(0, 2, ni) - 4*dmpo(0, 3, ni)
                + 4*dmpo(1, 0, ni) - 6*dmpo(1, 1, ni)
                + 4*dmpo(1, 2, ni) - dmpo(1, 3, ni))
    cubic_p2 = (right2
                - 6*dmpo(n-1, n-1, ni) + 4*dmpo(n-1, n-2, ni)
                - dmpo(n-1, n-3, ni))
    cubic_p3 = (right3
                - 6*dmpo(n-2, n-1, ni) + 4*dmpo(n-2, n-2, ni)
                - dmpo(n-2, n-3, ni)
                - 20*dmpo(n-1, n-1, ni) + 15*dmpo(n-1, n-2, ni)
                - 4*dmpo(n-1, n-3, ni))
    boundary_p2 = f_boundary * (
        dmps(n-2, ni) + 4*dmps(n-1, ni))
    boundary_p3 = f_boundary * (
        dmps(n-3, ni) + 4*dmps(n-2, ni) + 10*dmps(n-1, ni))
    cubic_taps = (
        cubic_m2 @ mps,
        cubic_m1 @ mps,
        mps,
        right1 @ mps + f_boundary*dmps(n-1, ni),
        cubic_p2 @ mps + boundary_p2,
        cubic_p3 @ mps + boundary_p3,
    )

    # The cubic operators agree with periodic shifts on every interior cell,
    # and already replace wrapped entries with the required ghost samples.
    # Applying full TT masks here would only inflate the intermediate ranks.
    return {
        'kernel': kernel,
        'boundary': closure,
        'nc': nc,
        'fscale': fscale,
        'taps': cubic_taps,
        'label_count': 6,
        'coarse_rounded': False,
    }


def qtt_I_1D_round_coarse(prepared, eps=1e-15):
    """Round the sum of labeled MPO shifts as one coarse block TT.

    The physical label is the final mode, so different shifts remain distinct
    columns during compression rather than being summed before multiplication
    by their polynomial weights.  The entire coarse block is rounded once.
    """
    taps = prepared['taps']
    count = len(taps)
    depth = len(taps[0].cores)
    if count != prepared['label_count'] or any(
            tap.N != taps[0].N for tap in taps):
        raise ValueError('coarse TTs must share a shape and match the label count')
    cores = []
    if depth == 1:
        mode = taps[0].cores[0].shape[1]
        core = tn.zeros(
            (1, mode, count), dtype=taps[0].cores[0].dtype,
            device=taps[0].cores[0].device)
        for label, tap in enumerate(taps):
            core[0, :, label] = tap.cores[0][0, :, 0]
        cores.append(core)
    else:
        cores.append(tn.cat([tap.cores[0] for tap in taps], dim=2))
        for site in range(1, depth - 1):
            left_sizes = [tap.cores[site].shape[0] for tap in taps]
            right_sizes = [tap.cores[site].shape[2] for tap in taps]
            mode = taps[0].cores[site].shape[1]
            core = tn.zeros(
                (sum(left_sizes), mode, sum(right_sizes)),
                dtype=taps[0].cores[site].dtype,
                device=taps[0].cores[site].device)
            left_offset = right_offset = 0
            for tap, left_size, right_size in zip(
                    taps, left_sizes, right_sizes):
                core[left_offset:left_offset+left_size, :,
                     right_offset:right_offset+right_size] = tap.cores[site]
                left_offset += left_size
                right_offset += right_size
            cores.append(core)
        left_sizes = [tap.cores[-1].shape[0] for tap in taps]
        mode = taps[0].cores[-1].shape[1]
        last = tn.zeros(
            (sum(left_sizes), mode, count),
            dtype=taps[0].cores[-1].dtype,
            device=taps[0].cores[-1].device)
        left_offset = 0
        for label, (tap, left_size) in enumerate(zip(taps, left_sizes)):
            last[left_offset:left_offset+left_size, :, label] = (
                tap.cores[-1][:, :, 0])
            left_offset += left_size
        cores.append(last)

    # Encode the open shift bond as a physical label mode so torchtt can round
    # the block while retaining unit outer ranks.
    label_core = tn.eye(
        count, dtype=cores[-1].dtype, device=cores[-1].device).reshape(
            count, count, 1)
    rounded = dict(prepared)
    rounded['coarse_block'] = tntt.TT(cores + [label_core]).round(eps)
    if rounded['coarse_block'].N[-1] != count:
        raise RuntimeError('coarse block rounding did not preserve the shift label')
    rounded.pop('taps')
    rounded['coarse_rounded'] = True
    return rounded


def qtt_I_1D_polynomial_tails(prepared, p_derivative=0, eps=1e-15):
    """Build one left-labeled fine TT from the analytic kernel polynomials."""
    if p_derivative not in (0, 1, 2):
        raise ValueError('p_derivative must be 0, 1, or 2')
    kernel = prepared['kernel']
    if kernel == 'keys':
        shifted_coefficients = tn.tensor([
            [0, -1,  2, -1],
            [2,  0, -5,  3],
            [0,  1,  4, -3],
            [0,  0, -1,  1],
        ], dtype=tn.float64) / 2.0
    elif kernel == 'bspline':
        shifted_coefficients = tn.tensor([
            [1, -3,  3, -1],
            [4,  0, -6,  3],
            [1,  3,  3, -3],
            [0,  0,  0,  1],
        ], dtype=tn.float64) / 6.0
    elif kernel == 'six_tap':
        shifted_coefficients = tn.tensor([
            [-1,   3,  -3,   1],
            [ 4, -24,  30, -11],
            [30,   0, -54,  28],
            [ 4,  24,  30, -28],
            [-1,  -3,  -3,  11],
            [ 0,   0,   0,  -1],
        ], dtype=tn.float64) / 36.0
    else:
        raise ValueError('unsupported kernel in prepared coarse block')
    if prepared['nc'] < 1:
        raise ValueError('the fine polynomial block requires at least one mode')
    coefficients = d_coeff_mat(shifted_coefficients, p_derivative)
    tails = tuple(
        tntt.TT(qtt_polynomial_cores(row, prepared['nc']))
        for row in coefficients
    )
    count = len(tails)
    if count != prepared['label_count']:
        raise ValueError('polynomial count does not match the coarse shift label')
    depth = len(tails[0].cores)
    if eps == 0 and depth > 1:
        # Only the first core depends on the polynomial coefficients. All
        # labels share the same monomial translation cores and final powers.
        first = tn.cat([tail.cores[0] for tail in tails], dim=0)
        labels = tn.eye(count, dtype=first.dtype, device=first.device)[None]
        return tntt.TT([labels, first, *tails[0].cores[1:]])
    cores = []
    if depth == 1:
        mode = tails[0].cores[0].shape[1]
        core = tn.zeros(
            (count, mode, 1), dtype=tails[0].cores[0].dtype,
            device=tails[0].cores[0].device)
        for label, tail in enumerate(tails):
            core[label, :, 0] = tail.cores[0][0, :, 0]
        cores.append(core)
    else:
        right_sizes = [tail.cores[0].shape[2] for tail in tails]
        mode = tails[0].cores[0].shape[1]
        first = tn.zeros(
            (count, mode, sum(right_sizes)),
            dtype=tails[0].cores[0].dtype,
            device=tails[0].cores[0].device)
        right_offset = 0
        for label, (tail, right_size) in enumerate(zip(tails, right_sizes)):
            first[label, :, right_offset:right_offset+right_size] = (
                tail.cores[0][0])
            right_offset += right_size
        cores.append(first)
        for site in range(1, depth - 1):
            left_sizes = [tail.cores[site].shape[0] for tail in tails]
            right_sizes = [tail.cores[site].shape[2] for tail in tails]
            mode = tails[0].cores[site].shape[1]
            core = tn.zeros(
                (sum(left_sizes), mode, sum(right_sizes)),
                dtype=tails[0].cores[site].dtype,
                device=tails[0].cores[site].device)
            left_offset = right_offset = 0
            for tail, left_size, right_size in zip(
                    tails, left_sizes, right_sizes):
                core[left_offset:left_offset+left_size, :,
                     right_offset:right_offset+right_size] = tail.cores[site]
                left_offset += left_size
                right_offset += right_size
            cores.append(core)
        cores.append(tn.cat([tail.cores[-1] for tail in tails], dim=0))
    label_core = tn.eye(
        count, dtype=cores[0].dtype, device=cores[0].device).reshape(
            1, count, count)
    block = tntt.TT([label_core] + cores).round(eps)
    if block.N[0] != count:
        raise RuntimeError('tail block rounding did not preserve the shift label')
    return block


def qtt_I_1D_from_prepared(prepared, p_derivative=0, eps=1e-15,
                          polynomial_tails=None):
    """Contract separately rounded coarse and tail blocks into one TT.

    The contraction introduces no TT sum or uncontrolled rank growth, so the
    joined cores are already the requested representation and need no final
    global round.
    """
    if not prepared.get('coarse_rounded', False):
        raise ValueError('round the prepared coarse shifts before assembly')
    if p_derivative not in (0, 1, 2):
        raise ValueError('p_derivative must be 0, 1, or 2')
    if polynomial_tails is None:
        polynomial_tails = qtt_I_1D_polynomial_tails(
            prepared, p_derivative=p_derivative, eps=eps)
    coarse = prepared['coarse_block']
    count = prepared['label_count']
    if coarse.N[-1] != count or polynomial_tails.N[0] != count:
        raise ValueError('coarse and tail block TTs require matching shift labels')
    if polynomial_tails.N[1:] != [2]*prepared['nc']:
        raise ValueError('polynomial tails do not match the target fine scale')
    # Contract the two physical label legs.  Absorb the resulting bridge into
    # the first physical tail core, then omit both label cores from the output.
    bridge = coarse.cores[-1][:, :, 0] @ polynomial_tails.cores[0][0, :, :]
    first_tail = tn.einsum(
        'ab,bnc->anc', bridge, polynomial_tails.cores[1])
    joined_cores = (
        coarse.cores[:-1] + [first_tail] + polynomial_tails.cores[2:])
    return tntt.TT(joined_cores)


def qtt_I_1D_6tap_prepare(mps, fscale, f_boundary, eps=1e-15,
                          boundary='periodic_corrected'):
    """Compatibility wrapper for the single-SVD six-tap coarse preparation."""
    return qtt_I_1D_prepare(
        mps, fscale, f_boundary, kernel='six_tap', boundary=boundary)


def qtt_I_1D_6tap_round_coarse(prepared, eps=1e-15):
    """Compatibility wrapper for rounding the shared labeled coarse block."""
    return qtt_I_1D_round_coarse(prepared, eps=eps)


def qtt_I_1D_6tap_polynomial_tails(prepared, p_derivative=0, eps=1e-15):
    """Compatibility wrapper for the rounded six-tap fine block."""
    return qtt_I_1D_polynomial_tails(
        prepared, p_derivative=p_derivative, eps=eps)


def qtt_I_1D_6tap_from_prepared(prepared, p_derivative=0, eps=1e-15,
                                polynomial_tails=None):
    """Compatibility wrapper for label contraction without a final round."""
    return qtt_I_1D_from_prepared(
        prepared, p_derivative=p_derivative, eps=eps,
        polynomial_tails=polynomial_tails)
