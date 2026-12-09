import argparse, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.chiral_se3_gt import ChiralSE3GraphTransformer


def main():
    p = argparse.ArgumentParser(description="ChiralSE3-DFF parameter, ablation, and latency utility")
    p.add_argument("--list_params", action="store_true", help="Print parameter counts across architectures")
    p.add_argument("--profile", action="store_true", help="Run a short forward/backward throughput smoke profile")
    p.add_argument("--ablation", type=str, default=None, help="Ablation flag (e.g. wo_chirality_o3)")
    p.add_argument("--multiscale", action="store_true", help="Enable multi-scale RBF and Layer-2 vector transport")
    args = p.parse_args()

    if args.list_params or (not args.profile):
        configs = [
            ("Ala2 ChiralSE3-DFF (N=5, L=2, nf=96)", 5, 96, 2, False, None),
            ("Ala2 ChiralSE3-DFF (N=5, L=2, nf=64)", 5, 64, 2, False, None),
            ("Ala2 w/o Layer-2 Attn (N=5, L=2, nf=96)", 5, 96, 2, False, "wo_layer2_attn"),
            ("Chignolin ChiralSE3-DFF (N=10, L=3, nf=64)", 10, 64, 3, False, None),
            ("Chignolin ChiralSE3-DFF-MS (N=10, L=3, nf=64)", 10, 64, 3, True, None),
            ("Chignolin ChiralSE3-DFF (N=10, L=3, nf=128)", 10, 128, 3, False, None),
            ("Protein G ChiralSE3-DFF (N=56, L=3, nf=96)", 56, 96, 3, False, None),
        ]
        for label, nb, nf, nl, ms, ab in configs:
            m = ChiralSE3GraphTransformer(nb, nf, n_layers=nl, multiscale=ms, ablation=ab)
            print(f"{label:48s}: {sum(x.numel() for x in m.parameters()):,d} params")

    if args.profile:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = ChiralSE3GraphTransformer(5, 96, device=dev, n_layers=2, multiscale=args.multiscale, ablation=args.ablation)
        x = torch.randn(128, 5, 3, device=dev)
        h = torch.eye(5, device=dev)
        t = torch.rand(128, device=dev)
        m.train()
        for _ in range(3):
            m(x, h, t).pow(2).sum().backward()
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            m(x, h, t).pow(2).sum().backward()
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        print(f"Profile on {dev} (bs=128, N=5): {20.0/dt:.2f} train steps/s")


if __name__ == "__main__":
    main()
