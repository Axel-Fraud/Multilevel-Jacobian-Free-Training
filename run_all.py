"""Run all numerical experiments and verification with this Python environment."""
import argparse,os,sys,subprocess,time,json,platform
from pathlib import Path
ROOT=Path(__file__).resolve().parent
FILES={1:"P1_Analytic.py",2:"P2_Estimator.py",3:"P3_Training.py",4:"P4_Maze.py",5:"P5_Robustness.py"}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only",nargs="+",type=int,choices=FILES,help="Run selected numbered experiments")
    args=parser.parse_args()
    env=os.environ.copy();env.setdefault("OPENBLAS_NUM_THREADS","1");env.setdefault("OMP_NUM_THREADS","1")
    start=time.perf_counter()
    for n in args.only or FILES:
        print(f"\nRunning {FILES[n]}",flush=True)
        subprocess.run([sys.executable,str(ROOT/FILES[n])],check=True,cwd=ROOT,env=env)
    if args.only is None:subprocess.run([sys.executable,str(ROOT/"verify.py")],check=True,cwd=ROOT,env=env)
    import numpy,matplotlib,PIL
    metadata=dict(python=platform.python_version(),platform=platform.platform(),
        numpy=numpy.__version__,matplotlib=matplotlib.__version__,pillow=PIL.__version__,
        elapsed_seconds=time.perf_counter()-start,experiments=args.only or list(FILES),
        threads={k:env.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")})
    (ROOT/"Results/run_metadata.json").write_text(json.dumps(metadata,indent=2))
    print(f"\nFinished in {metadata['elapsed_seconds']:.1f} seconds. Figures and Results are ready.")

if __name__=="__main__":main()
