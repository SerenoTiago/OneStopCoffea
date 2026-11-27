#!/usr/bin/env python3
"""Jet eta-phi occupancy maps for the Run-3 2024 CR diagnostic campaign.

Reads <campaign>/plots/merged_histograms.pkl.  Colour = number of JETS per
jet-veto-map cell (native map binning: 82 eta x 72 phi cells, eta edges
non-uniform), not events.  For each control region and jet collection
(veto-candidate jets: pT > 15, TightLepVeto, EM fraction < 0.9, any |eta|;
htmissJet: pT > 30, |eta| < 5, tight ID or exempt):

* before / after the jet veto map: stages jvmN1 vs nom, side by side, same
  axes and the same logarithmic colour scale;
* jets in events removed by the veto map (jvmRemoved): all jets of the
  removed events;
* jets that triggered the veto (Jet.vetoMapHit in jvmRemoved events);
* individual panels of each.

Vetoed map cells are outlined.  The script asserts that veto-candidate jets
have zero occupancy in vetoed cells after the veto.  Combined 2024C-I and
per-era figures.  Output: <campaign>/plots/jet_eta_phi/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cr_diagnostics_common import (  # noqa: E402
    CAMPAIGN, ERAS, PIPELINES, SHORT, cms_label, load_merged, save, status_note, style,
)

import matplotlib.pyplot as plt  # noqa: E402

OUT = CAMPAIGN / "plots" / "jet_eta_phi"
JETSETS = {
    "vetoCandidate": "veto-candidate jets ($p_T$>15 GeV, TightLepVeto, EMF<0.9)",
    "htmissJet": "$H_T^{miss}$ jets ($p_T$>30 GeV, |$\\eta$|<5, ID or exempt)",
}
STAGE_TITLE = {
    "jvmN1": "Before jet veto map (N$-$1)",
    "nom": "After jet veto map (nominal)",
    "jvmRemoved": "Jets in events removed by the veto map",
    "hit": "Jets that triggered the veto",
}


def veto_outline(vetoed, eta_edges, phi_edges):
    """Line segments on the boundary of the vetoed cells."""
    segs = []
    ne, nphi = vetoed.shape
    for i in range(ne):
        for j in range(nphi):
            if not vetoed[i, j]:
                continue
            x0, x1, y0, y1 = eta_edges[i], eta_edges[i + 1], phi_edges[j], phi_edges[j + 1]
            if i == 0 or not vetoed[i - 1, j]:
                segs.append([(x0, y0), (x0, y1)])
            if i == ne - 1 or not vetoed[i + 1, j]:
                segs.append([(x1, y0), (x1, y1)])
            if j == 0 or not vetoed[i, j - 1]:
                segs.append([(x0, y0), (x1, y0)])
            if j == nphi - 1 or not vetoed[i, j + 1]:
                segs.append([(x0, y1), (x1, y1)])
    return segs


def draw(ax, values, eta, phi, norm, segs, title, xlim):
    masked = np.ma.masked_where(values <= 0, values)
    mesh = ax.pcolormesh(eta, phi, masked.T, norm=norm, cmap="viridis", rasterized=True)
    ax.add_collection(LineCollection(segs, colors="red", linewidths=0.7, alpha=0.9))
    ax.set_xlim(*xlim)
    ax.set_ylim(phi[0], phi[-1])
    ax.set_xlabel(r"Jet $\eta$")
    ax.set_ylabel(r"Jet $\phi$")
    ax.set_title(title, fontsize=13, pad=30)
    return mesh


def maps(H, jetset):
    em = H["CRD_JetEtaPhi"]
    hit = H["CRD_JetEtaPhiVetoHit"]
    return {
        "jvmN1": em["jvmN1", jetset, :, :].values(),
        "nom": em["nom", jetset, :, :].values(),
        "jvmRemoved": em["jvmRemoved", jetset, :, :].values(),
        "hit": hit["jvmRemoved", :, :].values(),
    }


def note(ax, text):
    ax.text(0.01, -0.16, text, transform=ax.transAxes, fontsize=9, va="top")


def make(merged, era, p, jetset, segs, vetoed, eta, phi, outdir, individual):
    H = merged["hists"][era][p]
    m = maps(H, jetset)
    xlim = (eta[0], eta[-1]) if jetset == "vetoCandidate" else (-5.2, 5.2)
    # zero occupancy of veto-candidate jets in vetoed cells after the veto
    in_vetoed_after = float(m["nom"][vetoed].sum())
    if jetset == "vetoCandidate" and in_vetoed_after != 0:
        raise RuntimeError(f"{era} {p}: {in_vetoed_after} veto-candidate jets in vetoed cells after the veto")
    n_events = {st: H["CRD_JetN"][st, :].values(flow=True).sum() for st in ("jvmN1", "nom", "jvmRemoved")}
    tag = "2024C$-$I" if era == "all" else f"2024{era}"
    label = f"{PIPELINES[p]}, {tag}"

    # ---- before / after (+ removed, + hit) comparison -------------------
    vmax = max(m["jvmN1"].max(), m["nom"].max(), 1)
    norm = LogNorm(vmin=1, vmax=vmax)
    fig, axes = plt.subplots(1, 2, figsize=(19, 7.2), constrained_layout=True)
    for ax, st in zip(axes, ("jvmN1", "nom")):
        mesh = draw(ax, m[st], eta, phi, norm, segs,
                    f"{STAGE_TITLE[st]}: {m[st].sum():,.0f} jets in {n_events[st]:,.0f} events", xlim)
    cbar = fig.colorbar(mesh, ax=axes, pad=0.01, fraction=0.03)
    cbar.set_label("Jet count")
    cms_label(axes[0], merged, era=era, fontsize=12)
    fig.suptitle(f"{label} | {JETSETS[jetset]}", fontsize=14, y=1.06)
    after_note = (f"veto-candidate jets in vetoed cells after veto: {in_vetoed_after:.0f}"
                  if jetset == "vetoCandidate" else
                  f"$H_T^{{miss}}$ jets in vetoed cells after veto: {in_vetoed_after:.0f} (not vetoed: veto uses $p_T$>15 TightLepVeto jets)")
    note(axes[0], "Red outline: cells vetoed by Summer24Prompt24_RunBCDEFGHI_V1 (jetvetomap). " + status_note(merged, era))
    note(axes[1], after_note)
    save(fig, outdir / f"{SHORT[p]}_{jetset}_before_after_jvm")

    # ---- removed events vs triggering jets ------------------------------
    vmax2 = max(m["jvmRemoved"].max(), m["hit"].max(), 1)
    norm2 = LogNorm(vmin=1, vmax=vmax2)
    fig, axes = plt.subplots(1, 2, figsize=(19, 7.2), constrained_layout=True)
    mesh = draw(axes[0], m["jvmRemoved"], eta, phi, norm2, segs,
                f"{STAGE_TITLE['jvmRemoved']}: {m['jvmRemoved'].sum():,.0f} jets, {n_events['jvmRemoved']:,.0f} events", xlim)
    draw(axes[1], m["hit"], eta, phi, norm2, segs,
         f"{STAGE_TITLE['hit']}: {m['hit'].sum():,.0f} jets", (eta[0], eta[-1]))
    cbar = fig.colorbar(mesh, ax=axes, pad=0.01, fraction=0.03)
    cbar.set_label("Jet count")
    cms_label(axes[0], merged, era=era, fontsize=12)
    fig.suptitle(f"{label} | left: {JETSETS[jetset]}; right: veto-candidate jets in a vetoed cell", fontsize=13, y=1.06)
    note(axes[0], "The veto map rejects whole events: left shows every jet of the removed events. " + status_note(merged, era))
    note(axes[1], "Triggering jets: veto-candidate jets lying in a vetoed cell (stage jvmRemoved).")
    save(fig, outdir / f"{SHORT[p]}_{jetset}_removed_vs_triggering")

    if not individual:
        return
    for st in ("jvmN1", "nom", "jvmRemoved") + (("hit",) if jetset == "vetoCandidate" else ()):
        nrm = norm if st in ("jvmN1", "nom") else norm2
        fig, ax = plt.subplots(figsize=(10.5, 7.2), constrained_layout=True)
        mesh = draw(ax, m[st], eta, phi, nrm, segs, f"{STAGE_TITLE[st]}", xlim if st != "hit" else (eta[0], eta[-1]))
        cbar = fig.colorbar(mesh, ax=ax, pad=0.01)
        cbar.set_label("Jet count")
        cms_label(ax, merged, era=era, fontsize=12)
        ax.text(0.01, -0.13, f"{label} | {JETSETS[jetset] if st != 'hit' else 'veto-candidate jets in vetoed cells'}",
                transform=ax.transAxes, fontsize=9, va="top")
        save(fig, outdir / "individual" / f"{SHORT[p]}_{jetset}_{st}")


def main():
    merged = load_merged()
    style()
    vm = merged["veto_map"]
    vetoed, eta, phi = vm["vetoed"], vm["eta_edges"], vm["phi_edges"]
    segs = veto_outline(vetoed, eta, phi)
    for era in ["all"] + ERAS:
        outdir = OUT / ("2024C-I" if era == "all" else f"per_era/2024{era}")
        for p in PIPELINES:
            for jetset in JETSETS:
                make(merged, era, p, jetset, segs, vetoed, eta, phi, outdir, individual=(era == "all"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
