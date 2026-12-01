"""
export_static.py -- bake the model's real outputs (gaps 10/30/60/90 %) and your measured results/ numbers into ONE html file you can open by double-click
(no server, no Python needed), e.g. to present on any laptop.   python demo/export_static.py
"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import Engine  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
def main(config="configs/lklg_medium.yaml", sets=None):
    E = Engine(config, sets)
    info = E.info()
    keep = {m["id"] for m in info["methods"]}
    def _trim(r):
        r["methods"] = {k: {a: b for a, b in v.items() if not (a == "std" and k != "lklg")} for k, v in r["methods"].items() if k in keep}
        return r
    pre = {int(g * 100): _trim(E.run_scenario(info["test_first"] + 25, g, 1)) for g in (0.1, 0.3, 0.6, 0.9)}

    import csv, glob
    def perf_numbers(cfg):
        name = cfg.run.name
        ev = os.path.join(cfg.run.out_dir, f"{name}_eval.json")
        sc = os.path.join(cfg.run.out_dir, f"{name}_scaling.csv")
        P = {}
        if os.path.exists(sc):
            rows = list(csv.DictReader(open(sc)))
            M = 2 ** 20
            P["grids"] = [r["grid"].replace("x", " × ") for r in rows]
            P["grid_last"] = P["grids"][-1].replace(" ", " ")
            r2 = lambda v: round(v, 3) if v < 1 else round(v, 2) if v < 10 else round(v, 1)
            P["mem_exp"] = [r2(float(r["bytes_explicit_B"]) / M) for r in rows]
            P["mem_loc"] = [r2(float(r["bytes_localised"]) / M) for r in rows]
            P["mem_lklg"] = [r2(float(r["bytes_lklg_gain"]) / M) for r in rows]
            P["ms_exp"] = [r2(float(r["ms_enoi_explicit"])) for r in rows]
            P["ms_loc"] = [r2(float(r["ms_enoi_localised"])) for r in rows]
            P["ms_lklg"] = [r2(float(r["ms_lklg_step"])) for r in rows]
        if os.path.exists(ev):
            d = json.load(open(ev))
            sc_ = {float(k): v for k, v in d["scores"].items()}
            ks = sorted(sc_)
            cv = [(k, sc_[k].get("lklg", {}).get("coverage")) for k in ks]
            cv = [(k, c) for k, c in cv if c is not None and c == c]
            if cv:
                P["cov_labels"] = [f"{round(k * 100)}% gap" for k, _ in cv]
                P["cov"] = [round(c, 2) for _, c in cv]
            p = d.get("cost", {}).get("lklg", {}).get("params")
            if p:
                P["params"] = int(p)
        print("measured numbers taken from", cfg.run.out_dir, ":", sorted(P) or "none found (using defaults)")
        return P
    PERF = perf_numbers(E.cfg)
    from metrics_data import load_metrics
    _m = load_metrics(E.cfg)
    if _m:
        PERF["metrics"] = _m
    from source_text import adapt
    SRC = E.cfg.data.source
    html = adapt(open(os.path.join(HERE, "index.html"), encoding="utf-8").read(), SRC)
    inject = f"<script>window.PRE_INFO={json.dumps(info)};window.PRE={json.dumps({k / 100: v for k, v in pre.items()})};window.PERF={json.dumps(PERF)};</script>"
    i = html.index("<script>\n")
    html = html[:i] + inject + "\n" + html[i:]
    site = os.path.join(HERE, "site")
    os.makedirs(site, exist_ok=True)
    open(os.path.join(site, "index.html"), "w", encoding="utf-8").write(html)
    open(os.path.join(site, "how-it-works.html"), "w", encoding="utf-8").write(adapt(open(os.path.join(HERE, "how-it-works.html"), encoding="utf-8").read(), SRC))
    print("wrote", site, "(open site/index.html; keep both files together)")

    # ---- one single file with both pages (hash router) ----
    how = adapt(open(os.path.join(HERE, "how-it-works.html"), encoding="utf-8").read(), SRC)
    M = html
    M = M.replace('href="index.html">Dashboard', 'href="#/" id="nvD">Dashboard').replace('href="how-it-works.html">How it works', 'href="#/how" id="nvH">How it works')
    M = M.replace('<a class="btn o" href="how-it-works.html">', '<a class="btn o" href="#/how">')
    M = M.replace("</nav>\n<header", '</nav>\n<div id="pgD">\n<header', 1)
    bi = how.index("</nav>") + len("</nav>")
    hbody = how[bi: how.index("<script>", bi)].replace('href="index.html#demo"', 'href="#/"').replace('href="index.html"', 'href="#/"')
    hs = how[how.index("<script>", bi) + 8: how.rindex("</script>")]
    si = M.index("<script>\n", M.index("<footer"))
    M = M[:si] + '</div>\n<div id="pgH" hidden>' + hbody + '</div>\n' + M[si:]
    router = """
    (function(){const hs=()=>{};})();
    """
    hs_wrapped = "<script>\n(function(){" + hs + "\nwindow.__perf0=()=>perf(0);})();\n</script>\n"
    route = """<script>
    (function(){const D=document.getElementById('pgD'),H=document.getElementById('pgH'),a=document.getElementById('nvD'),b=document.getElementById('nvH');
    function go(){const how=location.hash.indexOf('#/how')===0;D.hidden=how;H.hidden=!how;a.classList.toggle('on',!how);b.classList.toggle('on',how);window.scrollTo(0,0);if(how&&window.__perf0)window.__perf0()}
    window.addEventListener('hashchange',go);go()})();
    </script>
    """
    M = M.replace("</body></html>", hs_wrapped + route + "</body></html>")
    open(os.path.join(site, "LKLG_demo.html"), "w", encoding="utf-8").write(M)
    print("wrote", os.path.join(site, "LKLG_demo.html"))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lklg_medium.yaml")
    main(ap.parse_args().config)
