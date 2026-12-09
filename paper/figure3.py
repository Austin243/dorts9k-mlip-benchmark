"""Figure 3: median errors at the direct anchors of each reaction, as a profile plot.

Figure S3 tabulates the same medians (figureS1.py). Forces are shown at all five anchors. Energies are
absolute total errors relative to the reference endpoint. That error is zero at the reference endpoint
by construction, so the energies are shown at the three interior anchors.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter, NullLocator
import numpy as np

from common import COHORT_MODELS, COLORS, LABELS, check_text_inside, read, save
from figure2 import LEGEND_ORDER, MARKERS
from figureS1 import FORCE_LABELS, FORCE_ROLES, STYLE
from figure4 import CAP, GRACE, LW, PATTERN

ENERGY_ROLES = FORCE_ROLES[1:4]
# Both panels use the same width per anchor.
PANELS = [('force', FORCE_ROLES, FORCE_LABELS, (.008, 1.5), [.01, .1, 1], 'Median force RMSE (eV Å⁻¹)'),
          ('energy', ENERGY_ROLES, FORCE_LABELS[1:4], (.1, 40.), [.1, 1, 10], 'Median energy error (kcal/mol)')]
MARKER_SIZE = {'o': 4.6, 's': 4.2, 'D': 4.0, '^': 5.0, 'v': 5.0, 'P': 5.6}


def marker_style(model):
    return dict(color=COLORS[model], marker=MARKERS[model], markersize=MARKER_SIZE[MARKERS[model]],
                markeredgewidth=0)


def draw(ax, summary, models, metric, roles, labels, ylim, yticks, ylabel):
    values = (summary[summary.metric.eq(metric)].pivot(index='model', columns='location', values='median')
              .reindex(index=models, columns=roles).to_numpy())
    assert np.isfinite(values).all() and values.min() > ylim[0] and values.max() < ylim[1]
    x = np.arange(len(roles))
    for model, y in zip(models, values):
        ax.plot(x, y, linestyle=PATTERN[model], linewidth=LW, solid_capstyle='butt',
                dash_capstyle=CAP[model], **marker_style(model))
    ax.set_yscale('log')
    ax.set_xlim(-.5, len(roles) - .5)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(FixedLocator(x))
    ax.xaxis.set_major_formatter(FixedFormatter(labels))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.yaxis.set_major_formatter(FixedFormatter([f'{t:g}' for t in yticks]))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=20))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis='x', labelsize=9.5, pad=5)
    ax.set_ylabel(ylabel, fontsize=11, labelpad=3)


def render(summary, models, stem):
    width, height = 7.0, 4.50
    left, right, gap, top, ph = .70, .08, .84, .10, 2.80
    unit = (width - left - right - gap) / sum(len(panel[1]) for panel in PANELS)
    fig = plt.figure(figsize=(width, height))
    x0 = left
    for i, (metric, roles, labels, ylim, yticks, ylabel) in enumerate(PANELS):
        pw = unit * len(roles)
        ax = fig.add_axes([x0 / width, (height - top - ph) / height, pw / width, ph / height])
        draw(ax, summary, models, metric, roles, labels, ylim, yticks, ylabel)
        # The label starts to the right of the inward ticks on the left spine.
        ax.text(.14 / pw, .955, f'({chr(97 + i)})', transform=ax.transAxes, ha='left', va='top',
                fontsize=11, weight='bold')
        x0 += pw + gap
    handles = [Line2D([0], [0], linestyle=PATTERN[m], linewidth=LW + .2, label=LABELS[m],
                      dash_capstyle=CAP[m], **marker_style(m)) for m in LEGEND_ORDER]
    legend = fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .04 / height), ncol=3,
                        frameon=True, fancybox=False, edgecolor='black', framealpha=1,
                        handlelength=3.2, handletextpad=.6, columnspacing=1.6, labelspacing=.32, borderpad=.5)
    legend.get_frame().set_linewidth(.9)
    check_text_inside(fig)
    save(fig, stem)
    plt.close(fig)


def main():
    plt.rcParams.update(STYLE)
    plt.rcParams.update(GRACE)
    statistics = read('profile_statistics.csv')
    summary = statistics[statistics.cohort.eq('full')]
    models = COHORT_MODELS['full']
    assert set(summary.model) == set(models) and summary.n_reactions.eq(8474).all()
    assert sorted(LEGEND_ORDER) == sorted(models)
    render(summary, models, 'figure3')


if __name__ == '__main__':
    main()
