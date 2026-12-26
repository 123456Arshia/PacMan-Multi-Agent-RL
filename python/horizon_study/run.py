"""Run the paired, GPU-only finite-horizon ablations. CPU is available for smoke tests."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import json
import shutil
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from pursuit import phase2 as p
from pursuit.rl_train import potential
from flow_study import run as prior
from hybrid_study import run as previous
from .learner import components, Inference, network, POLICIES, OPTIONS

BASE = p.ROOT / "results/horizon"
SPLIT = p.ROOT / "maps/horizon"
OUT = p.ROOT / "runs/horizon"
TABLES = ("test_episodes.csv", "forecasts.f32", "test_g4.csv")


def signature(smoke, device):
    info = previous.signature(smoke, device)
    files = [BASE/"PROTOCOL.md", p.ROOT/"scripts/horizon_maps.py",
             *sorted((p.ROOT/"python/horizon_study").glob("*.py"))]
    if not smoke:
        files.append(SPLIT/"SHA256SUMS")
    info["source"].update({str(f.relative_to(p.ROOT)):p.digest(f) for f in files})
    info.update(policies=list(POLICIES), device=device, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,
                cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                parameter_counts={k:sum(x.numel() for x in network(k).parameters()) for k in POLICIES})
    return info


def setup(smoke, device, evaluate):
    if not smoke and device != "cuda":
        raise ValueError("Full runs require a CUDA GPU")
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA device. Select a GPU runtime in Colab.")
    p.init_worker()
    torch.backends.cuda.matmul.allow_tf32 = False
    out = OUT.with_name("horizon_smoke_"+device) if smoke else OUT
    if not smoke:
        subprocess.run([sys.executable, p.ROOT/"scripts/horizon_maps.py", "--check"], check=True)
    if evaluate and not (out/"frozen.json").exists():
        raise ValueError("Evaluation requires a frozen run")
    for key in ("models","train","starts","eval"):
        (out/key).mkdir(parents=True, exist_ok=True)
    path = out/"run.json"
    info = signature(smoke,device)
    if path.exists():
        if info != json.loads(path.read_text()):
            raise ValueError("Run inputs changed. Archive the previous run before restarting.")
    else:
        p.write_json(path,info)
    print("Device",device,info["gpu"],"Torch",info["torch"],"CUDA",info["cuda"],flush=True)
    return out


def read(out, seed, policy):
    path = p.checkpoint(out,seed,policy)
    obj = torch.load(path,map_location="cpu",weights_only=True)
    if (obj["seed"],obj["policy"],obj["run"],obj["log_sha"]) != (
            seed,policy,p.digest(out/"run.json"),p.digest(out/"train"/f"{path.stem}.csv")):
        raise ValueError(f"Mismatched weights {path}")
    model = network(policy)
    model.load_state_dict(obj["state"])
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError(f"Nonfinite model {path}")
    return model.eval()


def train_one(out,seed,policy,teacher,smoke,device):
    torch.manual_seed(seed)
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    agent,replay,collect = components(policy,teacher,device,256 if smoke else 16384)
    actor = Inference(agent.online,device)
    samples = np.random.default_rng([seed,712])
    n = 128 if smoke else p.TRANSITIONS
    log = []
    for i,maze in enumerate(p.schedule(seed)[:1 if smoke else p.BATCHES]):
        engine,graph = p.environment(maze)
        rng = np.random.default_rng([seed,i,151])
        target = (i+1)*n
        block = wins = 0
        while replay.total < target:
            starts = p.start_batch(maze,seed,i,phase2_dir=out,block=block)
            wins += collect(engine,graph,starts,actor,replay,prior.epsilon(i),rng,
                              max_steps=target-replay.total)
            block += 1
        losses = torch.stack([agent.update(replay,samples) for _ in range(n//64)])
        if replay.total != target or agent.updates != target//64 or not torch.isfinite(losses).all():
            raise ValueError(f"Incomplete or invalid training {policy} {seed} {i}")
        verified = agent.verify_device()
        peak = torch.cuda.max_memory_allocated() if device=="cuda" else 0
        log.append(dict(seed=seed,policy=policy,batch=i,map=maze.stem,epsilon=prior.epsilon(i),
                        blocks=block,captures=wins,transitions=n,updates=len(losses),
                        loss=losses.mean().item(),device=verified,peak_cuda_bytes=peak))
        if i%12 == 11:
            print(f"{policy} seed {seed} batch {i+1} · {verified} · {peak} peak bytes",flush=True)
    p.save_model(out,seed,policy,agent.online,log)


def freeze(out,seeds,smoke,device):
    info=json.loads((out/"run.json").read_text())
    if info != signature(smoke,device):
        raise ValueError("Inputs changed during the run")
    old = json.loads((prior.ARCHIVE/"frozen.json").read_text())
    files = {out/"run.json"}
    n = 128 if smoke else p.TRANSITIONS
    for seed in seeds:
        maps = p.schedule(seed)[:1 if smoke else p.BATCHES]
        for policy in POLICIES:
            read(out,seed,policy)
            path = p.checkpoint(out,seed,policy)
            log = out/"train"/f"{path.stem}.csv"
            files.update((path,log))
            with log.open() as f:
                rows = list(csv.DictReader(f))
            if [r["map"] for r in rows] != [m.stem for m in maps]:
                raise ValueError(f"Unpaired map order in {log}")
            for i,r in enumerate(rows):
                blocks = int(r["blocks"])
                if (int(r["batch"])!=i or int(r["seed"])!=seed or r["policy"]!=policy or
                    float(r["epsilon"])!=prior.epsilon(i) or int(r["transitions"])!=n or
                    int(r["updates"])!=n//64 or not np.isfinite(float(r["loss"])) or
                    r["device"]!=device or (device=="cuda" and int(r["peak_cuda_bytes"])<=0)
                    or not 1<=blocks<=n//32):
                    raise ValueError(f"Invalid training row {i} in {log}")
                for b in range(blocks):
                    name=f"starts/phase2-{maps[i].stem}-seed{seed}-batch{i}-block{b}.txt"
                    files.add(out/name)
                    if (b==0 or name in old) and old.get(name)!=p.digest(out/name):
                        raise ValueError(f"Changed start stream {name}")
    hashes = {str(f.relative_to(out)):p.digest(f) for f in sorted(files)}
    path = out/"frozen.json"
    if path.exists():
        if json.loads(path.read_text())!=hashes:
            raise ValueError("Frozen training artifacts changed")
    else:
        p.write_json(path,hashes)
    return p.digest(path)


def layouts(smoke):
    if smoke:
        return p.test_layouts(True)
    result=[]
    for line in (SPLIT/"test_set.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        maze,starts,evader=line.split()
        if evader!="P5" or (p.ROOT/maze).parent!=SPLIT/"test":
            raise ValueError("Unexpected map or opponent")
        result.append((p.ROOT/maze,p.ROOT/starts))
    if len(set(m.stem for m,_ in result))!=12:
        raise ValueError("Expected twelve unique horizon layouts")
    return result


def oracle(out,maze,starts,smoke):
    p.data.CACHE.mkdir(exist_ok=True,parents=True)
    path=out/"eval"/f"{maze.stem}.oracle"
    cmd=[p.ROOT/"build/imit/src/app/pm_oracle","--map",maze,"--cache",p.data.CACHE,
         "--threads","1","--labels","p5","--starts",starts,"--starts-out",path,
         "--opponents","P5","--eval-seed","0"]
    subprocess.run(cmd,cwd=p.ROOT,check=True,stdout=subprocess.DEVNULL)
    with path.open() as f:
        rows=list(csv.DictReader(f))
    if not smoke:
        with (SPLIT/"oracle"/f"{maze.stem}.csv").open() as f:
            if rows!=list(csv.DictReader(f)):
                raise ValueError(f"Changed oracle replay on {maze.stem}")
    return {int(r["start_id"]):int(r["T_start"]) for r in rows}


class Play(p.Controller):
    """Record the forecast for the actual first action, using the same legal mask."""
    def __init__(self,cached,model,device,policy):
        super().__init__(cached,Inference(model,device),penalty=0.)
        self.policy=policy
        self.first=None

    @torch.inference_mode()
    def choose(self,active):
        moves,repeated,changed=super().choose(active)
        if self.first is None:
            if not np.array_equal(active[:,0],np.arange(200)):
                raise ValueError("Expected 200 consecutive starts")
            features,_=self.graph.encode(active[:,1:])
            dist=self.model.forecast(torch.from_numpy(features))
            z=dist.cpu().numpy()[np.arange(len(active)),moves]
            if self.policy in OPTIONS:
                if z.shape!=(200,101) or np.any(z<0) or np.max(abs(z.sum(1)-1))>1e-5:
                    raise ValueError("Invalid hybrid forecast")
            else:
                z=z+potential(self.graph.graph,active[:,1:])[:,None]
                if z.shape!=(200,16):
                    raise ValueError("Expected 16 forecast particles")
            if not np.isfinite(z).all():
                raise ValueError("Nonfinite predictions")
            self.first=z
        self.model.remaining -= 1
        return moves,repeated,changed


def evaluate(out,maze,starts,seeds,smoke,device,frozen):
    folder=out/"eval"
    meta=folder/f"{maze.stem}.json"
    episodes=folder/f"{maze.stem}.csv"
    forecasts=folder/f"{maze.stem}.forecasts.f32"
    if all(f.exists() for f in (meta,episodes,forecasts)):
        record=json.loads(meta.read_text())
        if (record["frozen"]==frozen and record["episodes_sha"]==p.digest(episodes)
                and record["forecasts_sha"]==p.digest(forecasts)):
            return
    times=oracle(out,maze,starts,smoke)
    engine=p._engine.Layout(maze)
    graph=p.CachedGraph(p.Graph(*engine.graph()))
    wins,steps=p.g4_run(engine,starts)
    if smoke:
        p.verify_g4(engine,starts,p.reference_rows("G4","val")[maze.stem])
    rows=[]
    tmp=forecasts.with_suffix(".tmp")
    with tmp.open("wb") as f:
        for seed in seeds:
            for policy in POLICIES:
                model=read(out,seed,policy).to(device)
                player=Play(graph,model,device,policy)
                played=p.play(engine,starts,player)
                if len(played)!=200 or next(model.parameters()).device.type!=device:
                    raise RuntimeError("Incomplete episodes or incorrect inference device")
                for i,row in enumerate(played):
                    if i!=row["start_id"] or row["initial_T"]!=times[i] or row["switches"]:
                        raise ValueError("Episode audit mismatch")
                    rows.append(dict(map=maze.stem,seed=seed,policy=policy,**row))
                f.write(player.first.astype("<f4",copy=False).tobytes())
    tmp.replace(forecasts)
    p.write_csv(episodes,rows)
    p.write_json(meta,dict(frozen=frozen,episodes_sha=p.digest(episodes),
                           forecasts_sha=p.digest(forecasts),device=device,
                           g4=dict(map=maze.stem,captures=wins,episodes=200,steps=steps)))


def merge(out,maps,frozen):
    g4=[]
    for table,suffix,field in (("test_episodes.csv",".csv","episodes_sha"),
                               ("forecasts.f32",".forecasts.f32","forecasts_sha")):
        tmp=out/(table+".tmp")
        with tmp.open("wb") as dest:
            for i,(maze,_) in enumerate(maps):
                src=out/"eval"/(maze.stem+suffix)
                record=json.loads((out/"eval"/(maze.stem+".json")).read_text())
                if record["frozen"]!=frozen or record[field]!=p.digest(src):
                    raise ValueError("Changed evaluation shard")
                if field=="episodes_sha":
                    g4.append(record["g4"])
                with src.open("rb") as stream:
                    if i and field=="episodes_sha":
                        stream.readline()
                    shutil.copyfileobj(stream,dest)
        tmp.replace(out/table)
    p.write_csv(out/"test_g4.csv",g4)
    hashes=json.loads((out/"frozen.json").read_text())
    hashes["frozen.json"]=frozen
    for f in [*(out/t for t in TABLES),*sorted((out/"eval").glob("*.json"))]:
        hashes[str(f.relative_to(out))]=p.digest(f)
    (out/"SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n,h in sorted(hashes.items())))



def train_seed(task):
    out,seed,smoke,device = task
    torch.backends.cuda.matmul.allow_tf32 = False
    teacher=p.read_model(prior.ARCHIVE,seed,"gnn_il")
    start=monotonic()
    for policy in POLICIES:
        if not p.checkpoint(out,seed,policy).exists():
            train_one(out,seed,policy,teacher,smoke,device)
        print(f"{policy} seed {seed} done · {monotonic()-start:.1f}s",flush=True)
    return f"Finished training seed {seed}"


def test_map(task):
    torch.backends.cuda.matmul.allow_tf32 = False
    evaluate(*task)
    return f"Finished evaluation {task[1].stem}"


def dispatch(fn,tasks,jobs):
    if jobs==1:
        for task in tasks:
            print(fn(task),flush=True)
    else:
        p.parallel(fn,tasks,jobs)


def main():
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--mode",choices=["smoke","train","evaluate","all"],default="all")
    cmd.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    cmd.add_argument("--jobs",type=int,default=1,help="Independent workers sharing one GPU")
    args=cmd.parse_args()
    if args.jobs<1:
        cmd.error("Use at least one worker")
    smoke=args.mode=="smoke"
    out=setup(smoke,args.device,args.mode=="evaluate")
    seeds=(0,) if smoke else p.SEEDS
    if not (out/"frozen.json").exists():
        dispatch(train_seed,[(out,s,smoke,args.device) for s in seeds],args.jobs)
        p.environment.cache_clear()
    frozen=freeze(out,seeds,smoke,args.device)
    print("Frozen",len(seeds)*len(POLICIES),"models",frozen,flush=True)
    if args.mode=="train":
        return
    maps=layouts(smoke)
    dispatch(test_map,[(out,m,s,seeds,smoke,args.device,frozen) for m,s in maps],args.jobs)
    if freeze(out,seeds,smoke,args.device)!=frozen:
        raise ValueError("The training run changed during evaluation")
    merge(out,maps,frozen)
    print(f"Saved {len(maps)*len(seeds)*len(POLICIES)*200:,} episodes and forecasts in {out}")


if __name__=="__main__":
    main()
