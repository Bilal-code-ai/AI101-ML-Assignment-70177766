import json, re
R = json.load(open("results.json")); res = R["results"]; ab = R["ablation"]; t3 = R["three_class"]; cmx = R["confusion_matrix"]
f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"; pc = lambda x: f"{x*100:.1f}"
FAM = ["Logistic Regression", "Linear SVM", "LightGBM"]; LAB = {"Logistic Regression": "Logistic Reg.", "Linear SVM": "Linear SVM", "LightGBM": "LightGBM"}
keys = [(f, w) for f in FAM for w in ("none", "balanced")]
bestv = {k: (min if k == "ordinal_mae" else max)(res[f"{f}|{w}"][k] for f, w in keys) for k in ("acc", "macro_f1", "weighted_f1", "ordinal_mae")}
def cell(r, k, fmt=f3):
    s = fmt(r[k]); return f"\\textbf{{{s}}}" if abs(r[k] - bestv[k]) < 1e-12 else s
rows3 = ""
for f in FAM:
    for w in ("none", "balanced"):
        r = res[f"{f}|{w}"]; name = LAB[f] if w == "none" else ""
        rows3 += f"{name} & {'no' if w=='none' else 'balanced'} & {f3(r['val_macro_f1'])} & {cell(r,'acc')} & {cell(r,'macro_f1')} & {cell(r,'weighted_f1')} & {cell(r,'ordinal_mae')} \\\\\n"
    if f != FAM[-1]: rows3 += "\\addlinespace[1pt]\n"
bk = R["best_key"]; bf, bw = bk.split("|"); br = res[bk]
rows4 = ""
for k, nm in (("struct", "Structured only"), ("text", "Text only (TF-IDF)"), ("both", "Combined")):
    a = ab[k]; rows4 += f"{nm} & {a['n_features']:,} & {f3(a['acc'])} & {f3(a['macro_f1'])} & {f3(a['ordinal_mae'])} \\\\\n"
rows4 += f"\\addlinespace[1pt]\n3-class, trained directly & -- & {f3(t3['acc'])} & {f3(t3['macro_f1'])} & -- \\\\\n"
c3 = t3["collapsed_from_5class"]; rows4 += f"3-class, from 5-class preds. & -- & {f3(c3['acc'])} & {f3(c3['macro_f1'])} & -- \\\\\n"
def P(k): return res[k]["params"]
tot_err = sum(map(sum, cmx)) - sum(cmx[i][i] for i in range(5)); adj = R["adjacent_confusions"]
dF = {f: res[f"{f}|balanced"]["macro_f1"] - res[f"{f}|none"]["macro_f1"] for f in FAM}
ci = R["abl_gain_both_vs_text_ci95"]; rc = br["recall"]; ex = R["examples"]
def q(t, n=14):
    w = t.split(); return " ".join(w[:n]) + (" \\ldots" if len(w) > n else "")
def esc(s): return s.replace("&", "\\&").replace("%", "\\%").replace("$", "\\$").replace("#", "\\#").replace("_", "\\_")
def snip(k, a, n): return esc(q(ex[k]["text"][a:], n)) if False else esc(" ".join(ex[k]["text"].split()[a:a+n]))
tex = open("report_template.tex").read()
rep = {
 "n_clean": f"{R['n_clean']:,}", "n_raw": f"{R['n_raw']:,}", "n_empty": str(R["n_empty_text"]), "n_dup": str(R["n_dup_text"]), "n_after_empty": f"{R['n_raw']-R['n_empty_text']:,}",
 "bf": bf, "bw": "class-balanced " if bw == "balanced" else "", "bk_mf1": f3(br["macro_f1"]), "bk_acc": f3(br["acc"]), "bk_mae": f3(br["ordinal_mae"]), "bk_wf1": f3(br["weighted_f1"]),
 "bk_val": f3(br["val_macro_f1"]), "struct_mf1": f3(ab["struct"]["macro_f1"]), "text_mf1": f3(ab["text"]["macro_f1"]), "both_mf1": f3(ab["both"]["macro_f1"]),
 "maj": f"{R['rating_dist_pct']['5']:.1f}" if '5' in R['rating_dist_pct'] else f"{R['rating_dist_pct'][5]:.1f}",
 "d1": pc(R["rating_dist_pct"]["1"]) if "1" in R["rating_dist_pct"] else pc(R["rating_dist_pct"][1]),
 "words_mean": f"{R['words_mean']:.1f}", "words_med": f"{R['words_median']:.0f}", "age_mean": f"{R['age_mean']:.1f}", "age_sd": f"{R['age_sd']:.1f}", "age_min": str(R["age_min"]), "age_max": str(R["age_max"]),
 "ntr": f"{R['n_train']:,}", "nva": f"{R['n_val']:,}", "nte": f"{R['n_test']:,}", "ntf": f"{R['n_tfidf']:,}", "nstruct": str(ab["struct"]["n_features"]),
 "lr_none": str(P("Logistic Regression|none")["C"]), "lr_bal": str(P("Logistic Regression|balanced")["C"]), "svm_none": str(P("Linear SVM|none")["C"]), "svm_bal": str(P("Linear SVM|balanced")["C"]),
 "gb_none": str(P("LightGBM|none")["leaves"]), "gb_bal": str(P("LightGBM|balanced")["leaves"]), "gb_n": str(P("LightGBM|none")["n"]),
 "dist": " / ".join(f"{R['rating_dist_pct'][str(i)]:.1f}" for i in range(1,6)), "t3": rows3, "t4": rows4, "secs": f"{R['total_seconds']:.0f}", "py": R["python"], "sk": R["sklearn"], "lgb": R["lightgbm"],
 "dF_lr": f"{dF['Logistic Regression']:+.3f}".replace("-", "$-$"), "dF_svm": f"{dF['Linear SVM']:+.3f}".replace("-", "$-$"), "dF_gb": f"{dF['LightGBM']:+.3f}".replace("-", "$-$"),
 "acc_none_lr": f3(res["Logistic Regression|none"]["acc"]), "acc_bal_lr": f3(res["Logistic Regression|balanced"]["acc"]),
 "r1": f2(rc[0]), "r2": f2(rc[1]), "r3": f2(rc[2]), "r4": f2(rc[3]), "r5": f2(rc[4]),
 "adj_share": f"{R['share_errors_adjacent']*100:.1f}", "e45": str(adj["4-5"]), "e45p": f"{adj['4-5']/tot_err*100:.1f}", "e34": str(adj["3-4"]), "e23": str(adj["2-3"]), "toterr": f"{tot_err:,}",
 "gain": f"{R['abl_gain_both_vs_text']:+.3f}", "ci_lo": f"{ci[0]:+.3f}".replace("-", "$-$"), "ci_hi": f"{ci[1]:+.3f}",
 "t3_acc": f3(t3["acc"]), "t3_mf1": f3(t3["macro_f1"]), "c3_acc": f3(c3["acc"]), "c3_mf1": f3(c3["macro_f1"]), "t3_rneu": f2(t3["recall"][1]), "c3_rneu": f2(c3["recall"][1]),
 "w1": ", ".join(R["top_words_1star"][:5]), "w5": ", ".join(R["top_words_5star"][:5]),
 "dept_lo": f"{min(v for k,v in R['dept_pct_5star'].items() if k!='Missing'):.1f}", "dept_hi": f"{max(v for k,v in R['dept_pct_5star'].items() if k!='Missing'):.1f}",
 "wlen1": f"{R['words_by_rating']['1' if '1' in R['words_by_rating'] else 1]:.1f}", "wlen3": f"{R['words_by_rating']['3' if '3' in R['words_by_rating'] else 3]:.1f}", "wlen5": f"{R['words_by_rating']['5' if '5' in R['words_by_rating'] else 5]:.1f}",
}
for k, v in rep.items(): tex = tex.replace(f"<<{k}>>", v)
# example snippets are authored text blocks stored in examples.tex (written after reading the notebook output)
tex = tex.replace("<<EXAMPLES>>", open("examples.tex").read() if __import__("os").path.exists("examples.tex") else "")
left = re.findall(r"<<[^>]+>>", tex); assert not left, left
open("report/B3_Report.tex", "w").write(tex); print("ok")
