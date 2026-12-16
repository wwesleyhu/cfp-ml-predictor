"""Reports: cv_report.md, audit_report.md, holdout_report.md, prediction outputs, model_card.md,
reliability.png (TDD §10.4). Every output carries run_id, data_hash and audit status, and any
active audit override is repeated in every Markdown header.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .provenance import provenance_header_md, to_jsonable  # noqa: E402

# Reference palette (dataviz skill, references/palette.md), light mode; static PNG.
SURFACE, TEXT, TEXT_2, GRID, SERIES_1 = "#ffffff", "#191919", "#666666", "#e6e6e6", "#257de0"


def _ci(c: dict | None, nd: int = 4) -> str:
    if not c:
        return "n/a"
    return f"{c['mean']:+.{nd}f} [{c['lo']:+.{nd}f}, {c['hi']:+.{nd}f}]"


def _hp(h: dict) -> str:
    cap = h.get("margin_cap")
    cap_s = "" if cap is None else f", C={cap:g}"
    hl = h["half_life"]
    hl_s = "∞" if (hl == "inf" or (isinstance(hl, float) and math.isinf(hl))) else f"{float(hl):g}"
    return f"λ={float(h['lambda']):.3g}, H={hl_s}, norm={h['norm']}{cap_s}, γ₀={h['gamma0']}, λ_γ={float(h['lambda_gamma']):g}"


# --------------------------------------------------------------------------------------
# Reliability plot
# --------------------------------------------------------------------------------------
def plot_reliability(bins: list[dict], path: Path, title: str, subtitle: str) -> None:
    plt.rcParams.update({"font.size": 10, "svg.hashsalt": "cfbm"})
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    diag, = ax.plot([0.5, 1.0], [0.5, 1.0], ls=(0, (6, 4)), lw=1.5, color=TEXT_2, zorder=1)
    filled = [b for b in bins if b["n"]]
    band = None
    for b in filled:
        x = b["mean_pred"]
        band, = ax.plot([x, x], [b["band_lo"], b["band_hi"]], color="#b3b3b3", lw=6, solid_capstyle="butt",
                        zorder=2, alpha=0.9)
    # Reference line and band are identified in a key placed in the empty lower-right corner
    # (the one series, observed rate, needs no legend entry).
    handles = [diag] + ([band] if band is not None else [])
    labels = ["perfect calibration"] + (["90% consistency band"] if band is not None else [])
    ax.legend(handles, labels, loc="lower right", frameon=False, fontsize=8.5, labelcolor=TEXT_2)
    xs = [b["mean_pred"] for b in filled]
    ys = [b["observed"] for b in filled]
    ax.plot(xs, ys, color=SERIES_1, lw=2, zorder=3, solid_joinstyle="round", solid_capstyle="round")
    for b in filled:
        inside = b["within_band"]
        ax.plot(b["mean_pred"], b["observed"], "o", ms=8, zorder=4, color=SERIES_1,
                mfc=SERIES_1 if inside else SURFACE, mew=2)
        ax.annotate(f"n={b['n']}" + ("" if inside else " · outside band"), (b["mean_pred"], b["observed"]),
                    xytext=(7, -12), textcoords="offset points", fontsize=8.5, color=TEXT_2,
                    bbox={"fc": SURFACE, "ec": "none", "pad": 0.6, "alpha": 0.85})
    ax.set_xlim(0.48, 1.01)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Mean predicted P(favorite wins)", color=TEXT)
    ax.set_ylabel("Observed favorite win rate", color=TEXT)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2)
    fig.text(0.01, 0.975, title, fontsize=11.5, color=TEXT, weight="bold", ha="left", va="top")
    fig.text(0.01, 0.93, subtitle, fontsize=8.5, color=TEXT_2, ha="left", va="top")
    fig.text(0.01, 0.01, "Band: observed rates expected if calibrated (Bröcker & Smith 2007). "
             "Hollow dot = outside band.", fontsize=7.5, color=TEXT_2, ha="left")
    fig.subplots_adjust(top=0.85, bottom=0.15, left=0.11, right=0.98)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)


def reliability_md(bins: list[dict]) -> str:
    rows = ["| bin (P fav) | n | mean pred | observed | 90% consistency band | within |", "|---|---|---|---|---|---|"]
    for b in bins:
        if b["n"]:
            rows.append(f"| [{b['bin_lo']:.1f}, {b['bin_hi']:.1f}) | {b['n']} | {b['mean_pred']:.3f} | "
                        f"{b['observed']:.3f} | [{b['band_lo']:.3f}, {b['band_hi']:.3f}] | "
                        f"{'yes' if b['within_band'] else '**no**'} |")
        else:
            rows.append(f"| [{b['bin_lo']:.1f}, {b['bin_hi']:.1f}) | 0 | | | | |")
    return "\n".join(rows) + "\n"


# --------------------------------------------------------------------------------------
# cv_report.md
# --------------------------------------------------------------------------------------
def write_cv_report(cv: dict, prov: dict, audit, path: Path) -> None:
    sel, crit = cv["selection"], cv["success_criteria"]
    chosen = cv["chosen"]
    L = [f"# Phase A cross-validation report", "", provenance_header_md(prov, audit),
         "> ⚠️ **Read every number below as optimistic.** The 2014–2024 index values are end-of-season SP+ "
         "that already include the playoff games being predicted (dataset warning 1; audit override above). "
         "Relative comparisons between models are more trustworthy than absolute levels.", "",
         f"Dev seasons: {cv['dev_seasons']} · games: {cv['n_games']} · R1 home-field games: {cv['n_home_games']} "
         f"· excluded games: {cv['excluded_games'] or 'none'}", "",
         "## Decision", "",
         f"**Chosen model: {chosen['label']}** (lowest outer-LOSO log loss: {sel['best']}). "
         f"Frozen hyperparameters (plain LOSO on all 9 dev seasons): `{_hp(chosen['final_hparams'])}`.", ""]
    for c in sel["comparisons"]:
        L.append(f"- Tie-break vs simpler {c['simpler']}: Δ log loss ({c['best']} − {c['simpler']}) = "
                 f"{_ci(c['diff'])}; CI includes 0: **{c['ci_includes_zero']}**")
    L += ["", f"_Rule:_ {sel['rule']}", "", "## Success criteria (TDD §9)", "",
          f"- **S1** chosen beats B1 on dev log loss: **{'PASS' if crit['S1']['passed'] else 'FAIL'}** "
          f"({crit['S1']['model_log_loss']:.4f} vs {crit['S1']['b1_log_loss']:.4f}; Δ {_ci(crit['S1']['diff_ci'])})",
          f"- **S2** calibration: **{'PASS' if crit['S2']['passed'] else 'FAIL'}**: bins inside consistency "
          f"bands {crit['S2']['bins_within_band']}; calibration slope {crit['S2']['calibration_slope']['slope']:.2f} "
          f"[{crit['S2']['calibration_slope']['lo']:.2f}, {crit['S2']['calibration_slope']['hi']:.2f}] "
          "(1 = calibrated, < 1 = overconfident)",
          f"- **S3** market comparison: {crit['S3']['result']} (lines for {crit['S3']['n_with_lines']}/"
          f"{crit['S3']['n_games']} games)", "",
          "## Outer-LOSO results (9 dev seasons, every game scored once out of fold)", "",
          "| model | spec | grid | log loss | Brier | acc. | Δ vs B1 [90% CI] | Δ vs B0 [90% CI] |",
          "|---|---|---|---|---|---|---|---|"]
    for name, m in cv["models"].items():
        mm = m["metrics"]
        star = " ✅" if name == chosen["model"] else ""
        L.append(f"| {name}{star} | {m['label']} | {m['grid_size']} | {mm['log_loss']:.4f} | {mm['brier']:.4f} | "
                 f"{mm['accuracy']:.3f} | {_ci(m['vs']['B1'])} | {_ci(m['vs']['B0'])} |")
    b = cv["baselines"]
    L += [f"| B0 | coin flip | | {b['B0']['log_loss']:.4f} | {b['B0']['brier']:.4f} | {b['B0']['accuracy']:.3f} | | |",
          f"| B1 | seed, α in-fold | | {b['B1']['log_loss']:.4f} | {b['B1']['brier']:.4f} | {b['B1']['accuracy']:.3f} | | |",
          f"| B2 | market (de-vigged ML) | | {('%.4f' % b['B2']['log_loss']) if 'log_loss' in b['B2'] else 'n/a'} | | | "
          f"coverage {b['B2']['coverage']} | |", "",
          "Δ = model − baseline in mean per-game log loss; negative favours the model. CIs: season-block bootstrap "
          "over out-of-fold losses (TDD §9). Accuracy is reported, never used for decisions.", ""]
    notes = sorted({n for m in cv["models"].values() for n in m["grid_notes"]})
    if notes:
        L += ["Grid notes: " + "; ".join(notes), ""]
    L += ["## Calibration of the chosen model (out-of-fold, favourite-oriented, 5 bins)", "",
          "![reliability](reliability.png)", "", reliability_md(cv["calibration"]["bins"]),
          "## Home-field prior sensitivity (TDD §12)", "",
          f"Only {cv['n_home_games']} dev games have a home team, so γ is mostly its prior. Chosen spec re-run "
          "through nested LOSO with γ₀ at 0×, 1×, 2× the §6.4 default:", "",
          "| γ₀ | log loss | Brier |", "|---|---|---|"]
    for s in cv["gamma_sensitivity"]:
        L.append(f"| {s['gamma0']} | {s['log_loss']:.4f} | {s['brier']:.4f} |")
    L += ["", "## Hyperparameters chosen in each outer fold", ""]
    for name, m in cv["models"].items():
        L += [f"**{name}** ({m['label']}); final: `{_hp(m['final_hparams'])}`; selection LOSO loss "
              f"{m['final_selection_log_loss_optimistic']:.4f} (optimistic, it is the selection criterion)", "",
              "| held-out | T | chosen | inner LOSO loss |", "|---|---|---|---|"]
        for f in m["folds"]:
            L.append(f"| {f['held_out']} | {f['T']} | {_hp(f['chosen'])} | {f['inner_log_loss']:.4f} |")
        L.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")


# --------------------------------------------------------------------------------------
# Audit / holdout / prediction reports
# --------------------------------------------------------------------------------------
def write_audit_report(audit, prov: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Leakage audit\n\n" + provenance_header_md(prov, audit) + "\n" + audit.to_markdown())


def write_holdout_report(result: dict, prov: dict, audit, burned: bool, dev_ref: dict | None, path: Path) -> None:
    e, r = result["entry"], result["entry"]["results"]
    L = ["# Holdout evaluation (single shot, TDD §7.5)", "", provenance_header_md(prov, audit)]
    if burned:
        L += ["> 🔥 **THE HOLDOUT WAS BURNED**: re-scored with --i-know-this-burns-the-holdout. These numbers "
              "are no longer an untouched test.", ""]
    if r["failure_rule_warning"]:
        L += [f"> ❗ **{r['failure_rule_warning']}**", ""]
    L += [f"Model: {e['label']} · model hash `{e['model_hash']}` · attempt {e['attempt']} · {e['timestamp']}", "",
          f"Scored games: {r['n_games_scored']}; excluded: {', '.join(r['excluded_games']) or 'none'} "
          f"({r['excluded_reason']}).", "",
          "| | log loss | Brier | accuracy |", "|---|---|---|---|"]
    for k in ("model", "B1", "B0"):
        L.append(f"| {k} | {r[k]['log_loss']:.4f} | {r[k]['brier']:.4f} | {r[k]['accuracy']:.3f} |")
    L += ["", f"- Model log loss 90% CI (games resampled within season): [{r['model_log_loss_ci']['lo']:.4f}, "
          f"{r['model_log_loss_ci']['hi']:.4f}]",
          f"- Δ vs B1: {_ci(r['delta_vs_b1'])} · Δ vs B0: {_ci(r['delta_vs_b0'])}",
          f"- B2 market: coverage {r['B2']['coverage']}",
          f"- **S1b** (no worse than B1, point estimate): **{'PASS' if r['S1b_no_worse_than_B1'] else 'FAIL'}**"]
    if dev_ref:
        L += [f"- Dev nested-LOSO reference for the same spec: log loss {dev_ref['log_loss']:.4f}"]
    L += ["", "Per season:", "", "| season | n | log loss | Brier |", "|---|---|---|---|"]
    for s, m in r["per_season"].items():
        L.append(f"| {s} | {m['n']} | {m['log_loss']:.4f} | {m['brier']:.4f} |")
    L += ["", "Calibration (favourite-oriented):", "", reliability_md(r["calibration"]),
          "With ~14 scoreable games this is a check for gross overfitting/miscalibration, not a precise estimate."]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")


def add_provenance_columns(df: pd.DataFrame, prov: dict) -> pd.DataFrame:
    df = df.copy()
    for k in ("run_id", "data_hash", "audit_status"):
        df[k] = prov[k]
    return df


def write_prediction_outputs(pred: dict, prov: dict, audit, model_doc: dict, out_dir: Path,
                             holdout_info: dict) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    gp = add_provenance_columns(pred["game_probs"], prov)
    p1 = out_dir / "game_probs.csv"
    gp.to_csv(p1, index=False)
    ta = add_provenance_columns(pred["team_advancement"], prov)
    p2 = out_dir / "team_advancement.csv"
    ta.to_csv(p2, index=False)
    p3 = out_dir / "gamma_sensitivity.csv"
    add_provenance_columns(pred["gamma_sensitivity"], prov).to_csv(p3, index=False)
    p4 = out_dir / "pairwise_neutral.csv"
    pred["neutral_matrix"].to_csv(p4)
    summary = {"provenance": prov, "model_label": model_doc["label"], "bootstrap": pred["bootstrap"],
               "holdout": holdout_info, "mc_check": pred.get("mc_check")}
    p5 = out_dir / "predict_summary.json"
    p5.write_text(json.dumps(to_jsonable(summary), indent=2, sort_keys=True) + "\n")
    paths += [p1, p2, p3, p4, p5]
    # Human-readable summary
    L = ["# Bracket prediction", "", provenance_header_md(prov, audit)]
    if not holdout_info.get("scored"):
        L += ["> ❗ **The holdout was NOT scored before this production fit** (override used).", ""]
    if holdout_info.get("burned"):
        L += ["> 🔥 **The holdout was burned** (re-scored with override).", ""]
    if holdout_info.get("warning"):
        L += [f"> ❗ {holdout_info['warning']}", ""]
    L += [f"Model {model_doc['label']} fit on seasons {model_doc['usable_seasons']} (T={model_doc['T']}). "
          f"Bootstrap: {pred['bootstrap']['B_used']} season-block replicates; probability intervals are "
          f"5th–95th percentiles (TDD §8.4). With only {pred['bootstrap'].get('n_clusters', '?')} seasons these "
          f"bands are likely narrower than nominal: in the recovery simulation the percentile interval covered "
          f"~81–83% at nominal 90% (docs/decisions.md D22).", ""]
    bs = pred["bootstrap"]
    if "beta_ci" in bs:
        lvl = int(round(100 * bs["param_ci_level"]))
        betas = ", ".join(f"{b:.4g} [{lo:.4g}, {hi:.4g}]"
                          for b, lo, hi in zip(bs["beta_point"], bs["beta_ci"][0], bs["beta_ci"][1]))
        L += [f"Coefficients with {lvl}% few-cluster-corrected intervals (t(G−1)·√(G/(G−1))·SD_boot, D22): "
              f"β = {betas}; γ = {bs['gamma_point']:.4g} [{bs['gamma_ci'][0]:.4g}, {bs['gamma_ci'][1]:.4g}]."]
    L += ["", "| seed | team | P(QF) | P(SF) | P(F) | P(title) [5–95%] |", "|---|---|---|---|---|---|"]
    for r in pred["team_advancement"].sort_values("P_title", ascending=False).itertuples():
        L.append(f"| {r.seed} | {r.team} | {r.P_QF:.3f} | {r.P_SF:.3f} | {r.P_F:.3f} | "
                 f"{r.P_title:.3f} [{r.P_title_lo:.3f}, {r.P_title_hi:.3f}] |")
    L += ["", "First-round games:", "", "| home | away | P(home wins) [5–95%] |", "|---|---|---|"]
    r1 = pred["game_probs"][pred["game_probs"].round_possible == "R1"]
    for r in r1.itertuples():
        home_first = r.home_team == r.team_A
        p, lo, hi = (r.p, r.p_lo, r.p_hi) if home_first else (1 - r.p, 1 - r.p_hi, 1 - r.p_lo)
        away = r.team_B if home_first else r.team_A
        L.append(f"| {r.home_team} | {away} | {p:.3f} [{lo:.3f}, {hi:.3f}] |")
    if pred.get("mc_check"):
        mc = pred["mc_check"]
        L += ["", f"Monte Carlo cross-check (N={mc['N']}): max |z| = {mc['max_abs_z']:.2f}, "
                  f"{'PASS' if mc['passed'] else 'FAIL'} (TDD §8.5)."]
    p6 = out_dir / "prediction_report.md"
    p6.write_text("\n".join(L) + "\n")
    paths.append(p6)
    return paths


# --------------------------------------------------------------------------------------
# Model card (`cfbm report`)
# --------------------------------------------------------------------------------------
def write_model_card(out_dir: Path, exp_dir: Path, audit, prov: dict, ledger_summary: str,
                     holdout_entries: list[dict], path: Path) -> None:
    def load(p: Path):
        return json.loads(p.read_text()) if p.exists() else None

    cv = load(out_dir / "cv_results.json")
    mdev = load(out_dir / "model_dev.json")
    mall = load(out_dir / "model.json")
    pred = load(out_dir / "predict_summary.json")
    L = ["# Model card: CFB Playoff win-probability model", "", provenance_header_md(prov, audit),
         "## Status by phase (TDD §13)", "",
         f"- **Phase A** (pipeline + initial model): {'done' if cv else 'not run'}"
         + (f": chosen **{cv['chosen']['label']}**" if cv else ""),
         f"- **Phase B** (experiments): see ledger below",
         f"- **Phase C** (freeze → fit dev → holdout once): "
         + ("model_dev.json present" if mdev else "model_dev.json not fit yet")
         + (f"; holdout scored {len(holdout_entries)}×" if holdout_entries else "; holdout NOT scored"),
         f"- **Phase D** (fit all → predict): " + ("model.json present" if mall else "not run")
         + ("; predictions written" if pred else ""), ""]
    if cv:
        c = cv["chosen"]
        m = cv["models"][c["model"]]["metrics"]
        L += ["## Model", "",
              f"- Spec: {c['label']}; latent gap μ = βᵀΔx + γ·h, no intercept "
              f"({'logit link' if c['model'] != 'M2' else 'Gaussian margin, probit link'})",
              f"- Frozen hyperparameters: `{_hp(c['final_hparams'])}`",
              f"- Dev nested-LOSO: log loss {m['log_loss']:.4f}, Brier {m['brier']:.4f}, accuracy {m['accuracy']:.3f}",
              f"- vs B1 (seed): {_ci(cv['models'][c['model']]['vs']['B1'])}; vs B0: {_ci(cv['models'][c['model']]['vs']['B0'])}",
              f"- S1 {'PASS' if cv['success_criteria']['S1']['passed'] else 'FAIL'} · "
              f"S2 {'PASS' if cv['success_criteria']['S2']['passed'] else 'FAIL'} · S3 {cv['success_criteria']['S3']['result']}",
              "", "![reliability](reliability.png)", ""]
    for name, doc in (("Dev-scope fit (model_dev.json)", mdev), ("Production fit (model.json)", mall)):
        if doc:
            L += [f"## {name}", "", f"- seasons {doc['usable_seasons']}, T={doc['T']}, n={doc['n_games']}",
                  f"- coefficients {dict(zip(doc['coef_names'], [round(b, 4) for b in doc['params']['beta']]))}, "
                  f"γ={doc['params']['gamma']:.4f}" + (f", σ={doc['params']['sigma']:.3f}" if 'sigma' in doc['params'] else ""),
                  ""]
    L += ["## Holdout", ""]
    if holdout_entries:
        for e in holdout_entries:
            r = e["results"]
            L.append(f"- attempt {e['attempt']} ({e['timestamp']}{', BURNED' if e.get('burned_override') else ''}): "
                     f"log loss {r['model']['log_loss']:.4f} vs B1 {r['B1']['log_loss']:.4f}; "
                     f"S1b {'PASS' if r['S1b_no_worse_than_B1'] else 'FAIL'}")
    else:
        L.append("- not scored yet (Phase C, Wesley).")
    L += ["", "## Phase B experiment ledger", "", ledger_summary, "## Known limitations", "",
          "- Leakage: 2014–2025 index values are end-of-season SP+ (include the playoff games). Historical metrics "
          "are inflated until re-scored from end-of-regular-season SP+.",
          "- n ≈ 35 dev games; every delta has a wide season-block CI.",
          "- γ (home field) is identified from 4 dev games (8 with 2025); it is mostly its prior.",
          "- 2020 is unscored, so the 2020 holdout games cannot be evaluated.",
          "- No closing moneylines yet: B2 / S3 not evaluable (TDD O3).",
          "- QF onward treated as neutral (A3), including No. 1 Georgia's Peach Bowl in Atlanta in 2026.",
          "- Bracket probability bands are season-block bootstrap 5th–95th percentiles over ~11 seasons; in the "
          "TDD §11 recovery simulation that interval covered the true β only ~81–83% of the time at nominal 90%. "
          "Coefficient intervals use the few-cluster correction t(G−1)·√(G/(G−1)) (0.88–0.93 coverage; D22).", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")
