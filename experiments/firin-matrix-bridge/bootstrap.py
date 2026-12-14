"""Rebuild pinned upstream S171 native self-host compilers, without modifying upstream."""
import pathlib,sys,shutil,hashlib,json
up=pathlib.Path(sys.argv[1]).resolve()
bundle=pathlib.Path(sys.argv[2]).resolve()
out=pathlib.Path(sys.argv[3]).resolve()
out.mkdir(parents=True,exist_ok=False)
seed=up/"experiments/firin-selfhost-seed"
sys.path.insert(0,str(seed))
import test_s215_replay as upstream
text=(seed/"test_s215_replay.py").read_text()
start=text.index("    with tempfile.TemporaryDirectory() as td:")
end=text.index("        def timed_ir(raw):",start)
prefix=text[start:end]
capture="""
        for label,path in (("plain",plain),("clock",timer)):
            shutil.copytree(path,out/label)
        print("SELFHOST_FIXED_POINT",digest((plain/"emitter").read_bytes()),digest((timer/"emitter").read_bytes()),flush=True)
"""
namespace=dict(vars(upstream),bundle=bundle,out=out,shutil=shutil)
exec(compile("def build_bridge():\n"+prefix+capture+"\nbuild_bridge()\n","upstream_exact_bootstrap_prefix","exec"),namespace)
meta={label:{name:hashlib.sha256((out/label/name).read_bytes()).hexdigest() for name in ("lexer","parser","emitter")} for label in ("plain","clock")}
(out/"manifest.json").write_text(json.dumps(meta,indent=2))
