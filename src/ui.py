import html

import altair as alt
import librosa
import numpy as np
import pandas as pd
import streamlit as st

from src.config import FRAME_LENGTH, HOP_LENGTH, N_FFT, SR
from src.features import preemphasis
from src.vad import speech_segments

SIGNAL = "#3FC1D9"
INK = "#FFFFFF"
MUTED = "#B4B4B4"
FAINT = "#949494"
SURFACE = "#111111"
LINE = "#2E2E2E"
GRID = "#2B2B2B"
NEUTRAL_MARK = "#5A5A5A"
POSITIVE = "#3FC07A"
NEGATIVE = "#E5566F"
FONT = "IBM Plex Sans"

CSS = f"""
<style>
:root {{ --signal: {SIGNAL}; --muted: {MUTED}; --faint: {FAINT}; --line: {LINE}; --surface: {SURFACE}; }}
html, body {{ overflow-x: clip; }}
.block-container {{ max-width: 1180px; padding-top: 2.4rem; margin-left: auto; margin-right: auto; }}
h1 {{ font-size: 28px !important; font-weight: 600 !important; letter-spacing: -0.01em; }}
h2 {{ font-size: 20px !important; font-weight: 600 !important; }}
h3 {{ font-size: 16px !important; font-weight: 600 !important; }}
[data-testid="stBaseButton-primary"] p, [data-testid="stBaseButton-primary"] {{ color: #000000 !important; }}
[data-testid="stBaseButton-primaryFormSubmit"] p, [data-testid="stBaseButton-primaryFormSubmit"] {{ color: #000000 !important; }}
a:focus-visible, button:focus-visible, input:focus-visible, textarea:focus-visible, [role="tab"]:focus-visible, main:focus-visible, [tabindex]:focus-visible {{ outline: 2px solid {SIGNAL} !important; outline-offset: 2px; }}
.vl-lead {{ color: var(--muted); font-size: 16px; line-height: 24px; max-width: 640px; margin: -0.4rem 0 1.4rem 0; }}
.vl-kpis {{ display: grid; grid-template-columns: repeat(var(--n), minmax(0, 1fr)); border: 1px solid var(--line); border-radius: 8px; background: var(--surface); margin: 0.4rem 0 1.2rem 0; }}
.vl-kpi {{ padding: 14px 20px; border-left: 1px solid var(--line); min-width: 0; }}
.vl-kpi:first-child {{ border-left: none; }}
.vl-kpi .l {{ color: var(--muted); font-size: 13px; line-height: 18px; }}
.vl-kpi .v {{ color: #fff; font-size: 24px; line-height: 32px; font-weight: 500; font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.vl-kpi .v small {{ color: var(--faint); font-size: 14px; font-weight: 400; margin-left: 4px; }}
.vl-kpis.small .vl-kpi {{ padding: 10px 16px; }}
.vl-kpis.small .v {{ font-size: 18px; line-height: 26px; }}
.vl-decision {{ border: 1px solid var(--line); border-radius: 8px; background: var(--surface); padding: 18px 20px; margin: 0.6rem 0 1rem 0; }}
.vl-decision .row {{ display: flex; justify-content: space-between; align-items: baseline; gap: 16px; flex-wrap: wrap; }}
.vl-decision .t {{ font-size: 22px; line-height: 30px; font-weight: 600; color: #fff; }}
.vl-decision .d {{ color: var(--muted); font-size: 14px; margin-top: 4px; }}
.vl-pill {{ display: inline-block; font-size: 13px; line-height: 22px; padding: 0 10px; border-radius: 999px; font-weight: 500; }}
.vl-pill.ok {{ background: #172a1d; color: {POSITIVE}; }}
.vl-pill.ko {{ background: #2c1a20; color: {NEGATIVE}; }}
.vl-track {{ margin-top: 16px; }}
.vl-track .head {{ display: flex; justify-content: space-between; color: var(--muted); font-size: 13px; margin-bottom: 6px; }}
.vl-track .head b {{ color: #fff; font-weight: 500; font-variant-numeric: tabular-nums; }}
.vl-bar {{ position: relative; height: 10px; border-radius: 999px; background: #262626; }}
.vl-fill {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 999px; background: var(--signal); }}
.vl-thr {{ position: absolute; top: -5px; bottom: -5px; width: 0; border-left: 2px dashed #d0d0d0; }}
.vl-ends {{ position: relative; height: 18px; margin-top: 6px; color: var(--faint); font-size: 12px; font-variant-numeric: tabular-nums; }}
.vl-ends span {{ position: absolute; top: 0; white-space: nowrap; }}
.vl-ends .mid {{ transform: translateX(-50%); color: var(--muted); }}
.vl-lock {{ text-align: center; margin: 0.6rem 0 0.8rem 0; }}
.vl-lock .k {{ font-size: 13px; color: var(--muted); }}
.vl-lock .p {{ font-size: 20px; line-height: 30px; color: #fff; font-weight: 500; margin: 8px auto 0 auto; max-width: 520px; }}
.vl-welcome {{ border: 1px solid var(--line); border-radius: 8px; background: var(--surface); padding: 22px 24px; }}
.vl-welcome .n {{ font-size: 26px; line-height: 34px; font-weight: 600; color: #fff; }}
.vl-welcome .m {{ color: var(--muted); font-size: 14px; margin-top: 6px; }}
.vl-steps {{ margin: 0; padding-left: 1.2rem; color: #e6e6e6; }}
.vl-steps li {{ margin: 0 0 10px 0; line-height: 22px; }}
.vl-steps li span {{ color: var(--muted); }}
.vl-notes {{ color: var(--muted); font-size: 13px; line-height: 20px; padding-left: 1.1rem; margin: 0.8rem 0 0.5rem 0; }}
.vl-notes li {{ margin-bottom: 4px; }}
.vl-caption {{ color: var(--faint); font-size: 12px; margin-top: -6px; }}
@media (max-width: 640px) {{
  .vl-kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .vl-kpi:nth-child(odd) {{ border-left: none; }}
  .vl-kpi:nth-child(n+3) {{ border-top: 1px solid var(--line); }}
}}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(value):
    return html.escape(str(value))


def lead(text):
    st.markdown(f'<p class="vl-lead">{esc(text)}</p>', unsafe_allow_html=True)


def kpi_strip(items, small=False):
    cells = []
    for label, value, unit in items:
        suffix = f"<small>{esc(unit)}</small>" if unit else ""
        cells.append(f'<div class="vl-kpi"><div class="l">{esc(label)}</div><div class="v">{esc(value)}{suffix}</div></div>')
    cls = "vl-kpis small" if small else "vl-kpis"
    st.markdown(f'<div class="{cls}" style="--n:{len(items)}">{"".join(cells)}</div>', unsafe_allow_html=True)


def score_track(score, threshold, lo=-2.0, hi=3.0):
    lo = min(lo, np.floor(min(score, threshold)))
    hi = max(hi, np.ceil(max(score, threshold)))
    pct = lambda v: 100.0 * (v - lo) / (hi - lo)
    fill = max(0.0, min(100.0, pct(score)))
    thr = pct(threshold)
    return (
        f'<div class="vl-track"><div class="head"><span>Score LLR <b>{score:.2f}</b></span><span>Seuil <b>{threshold:.2f}</b></span></div>'
        f'<div class="vl-bar"><div class="vl-fill" style="width:{fill:.1f}%"></div><div class="vl-thr" style="left:{thr:.1f}%"></div></div>'
        f'<div class="vl-ends"><span style="left:0">{lo:g}</span><span class="mid" style="left:{thr:.1f}%">seuil</span><span style="right:0">{hi:g}</span></div></div>'
    )


def pending_result(threshold, text):
    pct = 100.0 * (threshold + 2.0) / 5.0
    st.markdown(
        f'<div class="vl-decision"><div class="row"><div class="t" style="color:{MUTED}">En attente d’un enregistrement</div></div>'
        f'<div class="d">{esc(text)}</div>'
        f'<div class="vl-track"><div class="head"><span>Score LLR <b>—</b></span><span>Seuil <b>{threshold:.2f}</b></span></div>'
        f'<div class="vl-bar"><div class="vl-thr" style="left:{pct:.1f}%"></div></div>'
        f'<div class="vl-ends"><span style="left:0">-2</span><span class="mid" style="left:{pct:.1f}%">seuil</span><span style="right:0">3</span></div></div></div>',
        unsafe_allow_html=True,
    )


def notes(items):
    rows = "".join(f"<li>{esc(t)}</li>" for t in items)
    st.markdown(f'<ul class="vl-notes">{rows}</ul>', unsafe_allow_html=True)


def decision(accepted, title, detail, score=None, threshold=None):
    pill = '<span class="vl-pill ok">Accepté</span>' if accepted else '<span class="vl-pill ko">Refusé</span>'
    track = score_track(score, threshold) if score is not None and threshold is not None else ""
    st.markdown(
        f'<div class="vl-decision"><div class="row"><div class="t">{esc(title)}</div>{pill}</div>'
        f'<div class="d">{esc(detail)}</div>{track}</div>',
        unsafe_allow_html=True,
    )


def lock_prompt(label, phrase):
    st.markdown(f'<div class="vl-lock"><div class="k">{esc(label)}</div><div class="p">« {esc(phrase)} »</div></div>', unsafe_allow_html=True)


def welcome(name, role_label, method):
    st.markdown(
        f'<div class="vl-welcome"><div class="n">Bienvenue, {esc(name)}</div>'
        f'<div class="m">Connecté en tant que {esc(role_label)}, par {esc(method)}.</div></div>',
        unsafe_allow_html=True,
    )


def steps(items):
    rows = "".join(f"<li>{esc(t)} <span>{esc(d)}</span></li>" for t, d in items)
    st.markdown(f'<ol class="vl-steps">{rows}</ol>', unsafe_allow_html=True)


def caption(text):
    st.markdown(f'<div class="vl-caption">{esc(text)}</div>', unsafe_allow_html=True)


def _style(chart, height):
    return (
        chart.properties(height=height, background="transparent")
        .configure_view(stroke=None)
        .configure_axis(labelColor=FAINT, titleColor=MUTED, labelFont=FONT, titleFont=FONT, labelFontSize=12, titleFontSize=12, gridColor=GRID, domain=False, tickColor=GRID)
        .configure_legend(labelColor=MUTED, labelFont=FONT, labelFontSize=12, title=None, orient="top-right", symbolType="square")
    )


def waveform_chart(y, sr=SR, points=1400):
    y = np.asarray(y, dtype=np.float32)
    step = max(1, len(y) // points)
    n = len(y) // step
    blocks = y[: n * step].reshape(n, step)
    t = (np.arange(n) * step + step / 2) / sr
    env = pd.DataFrame({"t": t, "lo": blocks.min(axis=1), "hi": blocks.max(axis=1)})
    peak = float(max(np.abs(env[["lo", "hi"]]).max().max(), 1e-3))
    segs = pd.DataFrame(speech_segments(y, sr), columns=["start", "end"])
    x = alt.X("t:Q", title="Temps (s)", scale=alt.Scale(domain=[0, len(y) / sr], nice=False), axis=alt.Axis(tickCount=8, grid=False))
    yy = alt.Y("lo:Q", title=None, scale=alt.Scale(domain=[-peak, peak]), axis=None)
    wave = alt.Chart(env).mark_area(color=SIGNAL, opacity=1, interpolate="step").encode(x=x, y=yy, y2="hi:Q")
    layers = [wave]
    if len(segs):
        zones = alt.Chart(segs).mark_rect(color=INK, opacity=0.08).encode(x="start:Q", x2="end:Q")
        layers = [zones, wave]
    return _style(alt.layer(*layers), 150)


def spectrogram_chart(y, sr=SR, time_bins=220, freq_bins=48):
    S = np.abs(librosa.stft(preemphasis(y), n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=FRAME_LENGTH, window="hamming", center=False))
    S = librosa.amplitude_to_db(S, ref=np.max)
    f_edges = np.linspace(0, S.shape[0], freq_bins + 1).astype(int)
    t_edges = np.linspace(0, S.shape[1], min(time_bins, S.shape[1]) + 1).astype(int)
    grid = np.array([[S[f_edges[i]:f_edges[i + 1], t_edges[j]:t_edges[j + 1]].max() for j in range(len(t_edges) - 1)] for i in range(freq_bins)])
    frame_t = HOP_LENGTH / sr
    rows = []
    for i in range(freq_bins):
        for j in range(len(t_edges) - 1):
            rows.append((t_edges[j] * frame_t, t_edges[j + 1] * frame_t, i * (sr / 2) / freq_bins, (i + 1) * (sr / 2) / freq_bins, max(grid[i, j], -80.0)))
    df = pd.DataFrame(rows, columns=["t0", "t1", "f0", "f1", "db"])
    chart = alt.Chart(df).mark_rect().encode(
        x=alt.X("t0:Q", title=None, scale=alt.Scale(domain=[0, len(y) / sr], nice=False), axis=alt.Axis(labels=False, ticks=False, grid=False)),
        x2="t1:Q",
        y=alt.Y("f0:Q", title=None, scale=alt.Scale(domain=[0, sr / 2], nice=False), axis=None),
        y2="f1:Q",
        color=alt.Color("db:Q", scale=alt.Scale(domain=[-80, 0], range=["#000000", SIGNAL]), legend=None),
        tooltip=[],
    )
    return _style(chart, 110)


def audio_panel(y, original_sr, duration):
    speech = sum(e - s for s, e in speech_segments(y))
    with st.container(border=True):
        st.markdown("**Analyse du signal**")
        kpi_strip([("Durée", f"{duration:.1f}", "s"), ("Parole détectée", f"{speech:.1f}", "s"), ("Fréquence d'origine", f"{original_sr / 1000:g}", "kHz")], small=True)
        st.altair_chart(waveform_chart(y), width="stretch", theme=None)
        caption("Zones claires : parole retenue par la détection d'activité vocale (énergie + ZCR).")
        st.altair_chart(spectrogram_chart(y), width="stretch", theme=None)
        caption("Spectrogramme de 0 à 8 kHz (bas en haut) : fenêtre de Hamming 25 ms, pas 10 ms.")
        if speech < 2.0:
            st.warning("Moins de 2 s de parole : le score est moins fiable. Parlez 3 à 5 secondes.")


def score_bars(scores, threshold, best):
    df = pd.DataFrame({"name": list(scores), "score": list(scores.values())}).sort_values("score", ascending=False)
    df["kind"] = np.where(df["name"] == best, "best", "other")
    lo = float(min(df["score"].min(), threshold, 0) - 0.3)
    hi = float(max(df["score"].max(), threshold) + 0.3)
    bars = alt.Chart(df).mark_bar(height=24).encode(
        y=alt.Y("name:N", sort=list(df["name"]), title=None, axis=alt.Axis(labelColor=INK, labelFontSize=14, ticks=False)),
        x=alt.X("score:Q", title="Score LLR", scale=alt.Scale(domain=[lo, hi], nice=False), axis=alt.Axis(tickCount=6, grid=True)),
        color=alt.Color("kind:N", scale=alt.Scale(domain=["best", "other"], range=[SIGNAL, NEUTRAL_MARK]), legend=None),
        tooltip=[alt.Tooltip("name:N", title="Personne"), alt.Tooltip("score:Q", title="Score", format=".3f")],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="#555555", strokeWidth=1).encode(x="x:Q")
    rule = alt.Chart(pd.DataFrame({"x": [threshold]})).mark_rule(color="#D0D0D0", strokeDash=[4, 3], strokeWidth=1.5).encode(x="x:Q")
    label = alt.Chart(pd.DataFrame({"x": [threshold], "t": [f"seuil {threshold:.2f}"]})).mark_text(color=MUTED, font=FONT, fontSize=12, dy=-8, align="left", dx=4, baseline="bottom").encode(x="x:Q", text="t:N", y=alt.value(0))
    return _style(alt.layer(zero, bars, rule, label), 50 + 46 * len(df))


def attempts_chart(log, days=14):
    end = pd.Timestamp.now(tz="UTC").normalize()
    index = pd.date_range(end - pd.Timedelta(days=days - 1), end, freq="D")
    frame = log.copy()
    frame["day"] = frame["time"].dt.normalize()
    counts = frame.groupby(["day", "accepted"]).size().unstack(fill_value=0).reindex(index, fill_value=0)
    for col in (True, False):
        if col not in counts:
            counts[col] = 0
    rows = []
    for day, r in counts.iterrows():
        rows.append({"day": day.strftime("%d/%m"), "Résultat": "Acceptées", "n": int(r[True]), "o": 0})
        rows.append({"day": day.strftime("%d/%m"), "Résultat": "Refusées", "n": int(r[False]), "o": 1})
    df = pd.DataFrame(rows)
    top = int(max(4, (counts[True] + counts[False]).max()))
    shown_days = list(dict.fromkeys(df["day"]))[::-2][::-1]
    chart = alt.Chart(df).mark_bar(width={"band": 0.7}, stroke="#000000", strokeWidth=1).encode(
        x=alt.X("day:O", title=None, sort=None, axis=alt.Axis(labelAngle=0, values=shown_days, grid=False)),
        y=alt.Y("n:Q", title=None, stack="zero", scale=alt.Scale(domain=[0, top], nice=True), axis=alt.Axis(tickMinStep=1, format="d", tickCount=4)),
        color=alt.Color("Résultat:N", scale=alt.Scale(domain=["Acceptées", "Refusées"], range=[SIGNAL, NEUTRAL_MARK]), legend=alt.Legend(orient="top", direction="horizontal", offset=4)),
        order=alt.Order("o:Q"),
        tooltip=[alt.Tooltip("day:O", title="Jour"), alt.Tooltip("Résultat:N"), alt.Tooltip("n:Q", title="Tentatives")],
    )
    return _style(chart, 210)


def score_distribution(genuine, impostor, threshold, bins=24):
    values = np.concatenate([genuine, impostor])
    lo, hi = float(np.floor(values.min() * 2) / 2), float(np.ceil(values.max() * 2) / 2)
    edges = np.linspace(lo, hi, bins + 1)
    rows = []
    for label, data in (("Clients (bonne personne)", genuine), ("Imposteurs", impostor)):
        counts, _ = np.histogram(data, bins=edges)
        rows += [{"x0": edges[i], "x1": edges[i + 1], "n": int(c), "Essais": label} for i, c in enumerate(counts) if c]
    df = pd.DataFrame(rows)
    top = int(df["n"].max()) + 1
    bars = alt.Chart(df).mark_bar(stroke="#000000", strokeWidth=1).encode(
        x=alt.X("x0:Q", title="Score LLR", scale=alt.Scale(domain=[lo, hi], nice=False), axis=alt.Axis(tickCount=8, grid=False)),
        x2="x1:Q",
        y=alt.Y("n:Q", title=None, stack=None, scale=alt.Scale(domain=[0, top]), axis=alt.Axis(tickMinStep=1, format="d", tickCount=4)),
        y2=alt.datum(0),
        color=alt.Color("Essais:N", scale=alt.Scale(domain=["Clients (bonne personne)", "Imposteurs"], range=[SIGNAL, NEUTRAL_MARK]), legend=alt.Legend(orient="top", direction="horizontal", offset=4)),
        tooltip=[alt.Tooltip("Essais:N"), alt.Tooltip("n:Q", title="Nombre")],
    )
    rule = alt.Chart(pd.DataFrame({"x": [threshold]})).mark_rule(color="#D0D0D0", strokeDash=[4, 3], strokeWidth=1.5).encode(x="x:Q")
    label = alt.Chart(pd.DataFrame({"x": [threshold], "t": [f"seuil {threshold:.2f}"]})).mark_text(color=MUTED, font=FONT, fontSize=12, align="left", dx=5, dy=4, baseline="top").encode(x="x:Q", y=alt.value(0), text="t:N")
    return _style(alt.layer(bars, rule, label), 220)


def action(page, label, icon, text):
    with st.container(border=True):
        st.page_link(page, label=label, icon=icon)
        caption(text)
