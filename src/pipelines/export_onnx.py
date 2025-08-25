import argparse, torch, onnx, onnxruntime as ort
from t2e_mapper.model import MLPProjector

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--text-dim", type=int, default=384)
    ap.add_argument("--spk-dim", type=int, default=192)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = MLPProjector(text_dim=args.text_dim, spk_dim=args.spk_dim, hidden=args.hidden, layers=args.layers)
    sd = torch.load(args.model_path, map_location="cpu")
    model.load_state_dict(sd)
    model.eval()

    dummy = torch.randn(1, args.text_dim)
    torch.onnx.export(model, dummy, args.out, input_names=["text_embed"], output_names=["spk_embed"],
                      dynamic_axes={"text_embed": {0: "batch"}},
                      opset_version=17)
    print(f"Exported to {args.out}")

if __name__ == "__main__":
    main()
