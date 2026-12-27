from corrcal.gpu.linalg import *
from corrcal.gpu.utils.tools import *
import time

class InvCovWorkspace:
    def __init__(self, diffuse, src, edges):

        nb = len(edges) - 1
        n_eig = diffuse.shape[1]
        n_src = src.shape[1]
        n_total = diffuse.shape[0]

        # ---- Diffuse level (Del_prime chain) ----
        self.temp2 = cp.empty((len(edges)-1, diffuse.shape[1], diffuse.shape[1]), dtype=cp.float32)
        self.L_del = cp.empty((len(edges)-1, diffuse.shape[1], diffuse.shape[1]), dtype=cp.float32)
        self.diffuse_bar = cp.empty((diffuse.shape[0], diffuse.shape[1]), dtype=cp.float32)
        
        # ---- source level (Sig_prime chain) ----
        # B: per-group factor, written by kernel 1, read by kernel 3.
        #    Fully overwritten each call -> cp.empty is safe.
        self.B = cp.empty((nb, n_src, n_eig), dtype=cp.float32)
        # M_sig: the single (n_src x n_src) capacitance Lambda. ACCUMULATOR
        #    (atomicAdd across groups) -> must be zeroed before every cap_reduce.
        self.M_sig = cp.zeros((n_src, n_src), dtype=cp.float32)
        # L_sig_inv: lower-tri inverse of chol(I + Lambda). Fully overwritten.
        self.L_sig_inv = cp.empty((n_src, n_src), dtype=cp.float32)
        # sig_prime (Sig_bar): the source-level output. Fully overwritten.
        self.sig_prime = cp.empty((n_total, n_src), dtype=cp.float32)

        #log determinant components
        self.out_diffuse_det = cp.empty((nb), dtype=cp.float32)
        self.out_source_det = cp.empty((1), dtype = cp.float32)


def inv_cov(noise, diffuse, source, edges, init_workspace, compute_det=False, assemble_det=True):
    """
    Custom kernel inverse covariance.
    
    compute_det  : also write the block log-determinants into
                   init_workspace.out_diffuse_det / out_source_det.
    assemble_det : with compute_det, also sum them into logdet here (CuPy ops)
                   and return (diffuse_bar, sig_prime, logdet). False returns
                   (diffuse_bar, sig_prime, None) and leaves the sum to the
                   caller (nll_tail does it inside its own launch).    """

    temp2 = make_small_blocks(
        noise, diffuse, edges, out = init_workspace.temp2
    )

    L_del_inv_T = fused_cholesky_inverse(
        temp2, edges, out=init_workspace.L_del, out_diffuse_det=init_workspace.out_diffuse_det if compute_det else None,
    )

    diffuse_bar = mul_temp_by_diffuse_chol(
        noise, diffuse, L_del_inv_T, init_workspace.diffuse_bar, edges
    )

    # ===================== source level (Sig_prime) ======================
    # M_sig is an accumulator: reset to zero before cap_reduce atomicAdds.
    init_workspace.M_sig.fill(0.0)
 
    # Kernel 1: build per-group B, accumulate Lambda into M_sig.
    B, M_sig = make_cap_reduce(
        source, diffuse_bar, noise, edges,
        init_workspace.B, init_workspace.M_sig
    )
    # sync()

    # Kernel 2: L_sig_inv = (chol(I + Lambda))^{-1}.
    L_sig_inv = fused_cholesky_inverse_sig(
        M_sig, out=init_workspace.L_sig_inv, out_source_det=init_workspace.out_source_det if compute_det else None
    )
 
    # Kernel 3: assemble Gamma and apply (L_sig^T)^{-1} -> sig_prime.
    sig_prime = apply_sig_prime_launch(
        source, diffuse_bar, noise, edges,
        B, L_sig_inv, init_workspace.sig_prime
    )

    if compute_det and not assemble_det:
        return diffuse_bar, sig_prime, None

    if compute_det:    
        logdet = 2.0* (cp.sum(init_workspace.out_diffuse_det) + init_workspace.out_source_det[0])
        return diffuse_bar, sig_prime, logdet
    else:
        return diffuse_bar, sig_prime
