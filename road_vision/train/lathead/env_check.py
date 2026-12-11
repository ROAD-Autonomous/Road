"""R35 DGX Spark (or any box) environment check for train/lathead. Exit 0 = ready to train on the device it reports.
  python -m train.lathead.env_check [--data DIR]"""
import argparse, importlib, json, os, platform, shutil, sys, time


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=None); ap.add_argument("--need_cuda", action="store_true")
    a = ap.parse_args(argv)
    rep, ok = dict(python=sys.version.split()[0], machine=platform.machine(), system=platform.platform()), True
    for mod in ("numpy", "cv2", "torch", "torchvision", "onnx", "onnxruntime"):
        try:
            m = importlib.import_module(mod); rep[mod] = getattr(m, "__version__", "?")
        except Exception as e:
            rep[mod] = f"MISSING ({type(e).__name__})"; ok = ok and mod == "torchvision"   # torchvision: r18 only
    try:
        import torch
        rep["torch_cuda_build"] = torch.version.cuda
        rep["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            rep["gpu"] = torch.cuda.get_device_name(0); rep["capability"] = list(torch.cuda.get_device_capability(0))
            rep["arch_list"] = torch.cuda.get_arch_list(); rep["bf16"] = torch.cuda.is_bf16_supported()
            x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16); torch.cuda.synchronize(); t0 = time.time()
            for _ in range(10):
                y = x @ x
            torch.cuda.synchronize(); rep["bf16_matmul_tflops"] = round(10 * 2 * 4096 ** 3 / (time.time() - t0) / 1e12, 1)
            rep["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
        elif a.need_cuda:
            ok = False; rep["error"] = "CUDA not available: CPU-only torch build or driver problem (see docs/CARLA_RUN.md 3-25)"
    except Exception as e:
        ok = False; rep["torch_error"] = repr(e)
    rep["cpu_count"] = os.cpu_count()
    if a.data:
        from train.lathead import dataset as D
        runs = D.find_runs([a.data]); rep["data_runs"] = len(runs)
        rep["data_free_gb"] = round(shutil.disk_usage(a.data).free / 2 ** 30, 1)
        ok = ok and len(runs) > 0
    rep["ready"] = ok
    print(json.dumps(rep, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
