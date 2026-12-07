#!/usr/bin/env python
"""验收报告生成器：聚合 03-算子交付/*/MANIFEST.yaml，生成验收总表与不达标汇总。

用法：
    python 04-一键验收/generate_report.py

输出：
    01-验收总览/验收总表.md     （替换 REPORT_TABLE_* 区间）
    01-验收总览/不达标汇总.md   （替换 NONCOMPLIANT_* 区间）
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPS_DIR = os.path.join(ROOT, "03-算子交付")
OVERVIEW_DIR = os.path.join(ROOT, "01-验收总览")

try:
    import yaml
except ImportError:
    print("[ERROR] 缺少 PyYAML：pip install pyyaml")
    sys.exit(1)

CATEGORY_TARGET = {"sparse_cv": 0.50, "cv": 0.80, "other": 0.90}
VERDICT_LABEL = {
    "direct": "✅ 直接达标",
    "exempt": "⚠️ 豁免达标（报告+持平）",
    "failed": "❌ 未达标",
}


def load_manifests():
    rows = []
    for name in sorted(os.listdir(OPS_DIR)):
        if name == "_TEMPLATE":
            continue
        mf = os.path.join(OPS_DIR, name, "MANIFEST.yaml")
        if not os.path.isfile(mf):
            print(f"[SKIP] {name} 无 MANIFEST.yaml")
            continue
        with open(mf, encoding="utf-8") as f:
            try:
                data = yaml.safe_load(f)
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] {name} MANIFEST.yaml 解析失败: {e}")
                continue
        rows.append((name, data))
    return rows


def build_table(rows):
    lines = []
    for name, m in rows:
        op = m.get("op", name)
        owner = m.get("owner", "-")
        corr = m.get("correctness", {}) or {}
        prec = m.get("precision", {}) or {}
        perf = m.get("perf", {}) or {}
        verdict = m.get("verdict", "failed")
        corr_txt = f"✅ {corr.get('cases','?')} 例" if corr.get("pass") else "❌"
        prec_txt = "✅" if prec.get("pass") else "❌"
        mfu = perf.get("mfu")
        mfu_txt = f"{mfu*100:.0f}%" if isinstance(mfu, (int, float)) else "-"
        tgt = perf.get("target", CATEGORY_TARGET.get(m.get("category", "other")))
        tgt_txt = f"{tgt*100:.0f}%" if isinstance(tgt, (int, float)) else "-"
        mbu = perf.get("mbu")
        mbu_txt = f"{mbu*100:.0f}%" if isinstance(mbu, (int, float)) else "-"
        reason = m.get("reason") or "-"
        report_link = os.path.join("..", "03-算子交付", name, m.get("report", "验收报告.md"))
        lines.append(
            f"| {op} | {owner} | {corr_txt} | {prec_txt} | "
            f"{mfu_txt} / {tgt_txt} | {VERDICT_LABEL.get(verdict, verdict)} | "
            f"{mbu_txt} | - | {reason} | [报告]({report_link}) |"
        )
    return lines


def build_summary(rows):
    n = len(rows)
    direct = sum(1 for _, m in rows if m.get("verdict") == "direct")
    exempt = sum(1 for _, m in rows if m.get("verdict") == "exempt")
    failed = sum(1 for _, m in rows if m.get("verdict") == "failed")
    return (f"合计 **{n}** 个算子：直接达标 {direct}，豁免达标 {exempt}，"
            f"未达标 {failed}。")


def build_noncompliant(rows):
    lines = []
    for name, m in rows:
        if m.get("verdict") == "direct":
            continue
        op = m.get("op", name)
        reason = m.get("reason") or "（待补充）"
        report_link = os.path.join("..", "03-算子交付", name, m.get("report", "验收报告.md"))
        lines.append(f"### {op}（{VERDICT_LABEL.get(m.get('verdict'), m.get('verdict'))}）\n"
                     f"- 原因摘要：{reason}\n"
                     f"- 五段评估分析见 [验收报告]({report_link})\n")
    return lines


def patch_section(path, marker_start, marker_end, content):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    pattern = re.compile(
        rf"({re.escape(marker_start)}\n).*?(\n{re.escape(marker_end)})", re.S)
    new = "\\1" + "\n".join(content) + "\\2"
    patched, cnt = pattern.subn(new, text)
    if cnt == 0:
        print(f"[WARN] {path} 中未找到 {marker_start} 标记，未替换")
        return
    with open(path, "w", encoding="utf-8") as f:
        f.write(patched)


def main():
    rows = load_manifests()
    if not rows:
        print("没有可聚合的算子（03-算子交付/ 下只有 _TEMPLATE 或缺少 MANIFEST.yaml）。")
        return
    patch_section(
        os.path.join(OVERVIEW_DIR, "验收总表.md"),
        "<!-- REPORT_TABLE_START -->", "<!-- REPORT_TABLE_END -->",
        build_table(rows))
    patch_section(
        os.path.join(OVERVIEW_DIR, "验收总表.md"),
        "<!-- REPORT_SUMMARY_START -->", "<!-- REPORT_SUMMARY_END -->",
        [build_summary(rows)])
    patch_section(
        os.path.join(OVERVIEW_DIR, "不达标汇总.md"),
        "<!-- NONCOMPLIANT_START -->", "<!-- NONCOMPLIANT_END -->",
        build_noncompliant(rows) or ["> 暂无未过线算子。"])
    print(f"完成：共聚合 {len(rows)} 个算子 → 01-验收总览/ 已更新。")


if __name__ == "__main__":
    main()
