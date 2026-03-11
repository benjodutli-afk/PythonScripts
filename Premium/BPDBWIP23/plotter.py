# plotter.py
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import host_subplot
import mpl_toolkits.axisartist as AA

from io_utils import online_linestyles, offline_markers, is_frequent_timeseries


def make_multiaxis_plot(
    data_df,
    selected_base_vars,
    run_ids,
    axis_settings,
    *,
    legend_outside_left: bool,
    show_legend: bool,
    show_experiment_in_legend: bool,
    highlight_enabled: bool,
    highlighted_run_ids: set[str],
    store_run_id_in_gid: bool = True,
):
    """
    Returns a matplotlib Figure or None.

    data_df is expected to contain:
      Time [h], Value, Base Variable, RunId, RunName, ExperimentNames

    "Source" may be present in the data, but it is ignored for styling.
    Plot styling (line vs markers) is decided purely by sampling-frequency heuristics.
    """
    if data_df is None or data_df.empty:
        return None
    if not selected_base_vars:
        return None
    if not run_ids:
        return None

    # Fade only if highlighting is enabled AND we have some highlighted AND >1 run plotted
    fade_others = highlight_enabled and len(highlighted_run_ids) > 0 and len(run_ids) > 1

    # Title
    title_txt = f"Process {data_df['RunName'].iloc[0]}" if len(run_ids) == 1 else "Process comparison"

    cmap = plt.get_cmap("tab10")
    if len(run_ids) == 1:
        # single run: color by variable
        var_color_map = {v: cmap(i % cmap.N) for i, v in enumerate(selected_base_vars)}
        run_color_map = {}
    else:
        # multi-run: color by run name
        run_names = []
        for rid in run_ids:
            sub = data_df[data_df["RunId"] == rid]
            run_names.append(sub["RunName"].iloc[0] if not sub.empty else rid)
        run_color_map = {rn: cmap(i % cmap.N) for i, rn in enumerate(run_names)}
        var_color_map = {}

    online_style = lambda i: online_linestyles[i % len(online_linestyles)]
    offline_marker = lambda i: offline_markers[i % len(offline_markers)]

    fig = plt.figure(figsize=(10, 6))
    host = host_subplot(111, axes_class=AA.Axes)
    host.set_title(title_txt, fontsize=14, pad=12)

    left_margin = 0.15
    right_margin = 0.75
    if legend_outside_left:
        left_margin = 0.30
    plt.subplots_adjust(left=left_margin, right=right_margin)

    # Create parasite axes for each extra variable
    parasite_axes = []
    for i in range(1, len(selected_base_vars)):
        par = host.twinx()
        offset = 60 * i
        new_ax = par.get_grid_helper().new_fixed_axis
        par.axis["right"] = new_ax(loc="right", axes=par, offset=(offset, 0))
        par.axis["right"].toggle(all=True)
        parasite_axes.append(par)
    axes = [host] + parasite_axes

    # Plot each variable on its own axis
    for i, var in enumerate(selected_base_vars):
        ax = axes[i]
        ax.set_ylabel(var, fontsize=12)
        if i == 0:
            ax.set_xlabel("Time [h]", fontsize=12)

        s = axis_settings.get(
            var, {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False}
        )
        scale = (s.get("scale") or "linear").lower()
        force0 = bool(s.get("force0", False))
        user_auto = bool(s.get("auto", True))
        user_ymin = s.get("ymin", None)
        user_ymax = s.get("ymax", None)
        ax.set_yscale(scale)

        ls = online_style(i)
        mk = offline_marker(i)

        offline_present = False
        min_pos = float("inf")

        for rid in run_ids:
            sub_run = data_df[data_df["RunId"] == rid]
            if sub_run.empty:
                continue

            run_name = sub_run["RunName"].iloc[0]
            exp_names = sub_run["ExperimentNames"].iloc[0] if "ExperimentNames" in sub_run.columns else ""

            if len(run_ids) == 1:
                color = var_color_map.get(var, "black")
            else:
                color = run_color_map.get(run_name, "black")

            # Highlight styling
            if fade_others and rid not in highlighted_run_ids:
                alpha = 0.4
                lw = 1
                zorder = 1
            else:
                alpha = 0.9
                lw = 1
                zorder = 2

            # Legend label
            label_base = f"{var} - {run_name}"
            if show_experiment_in_legend and exp_names:
                label_txt = f"{label_base} ({exp_names})"
            else:
                label_txt = label_base

            gave_label = False

            sub = sub_run[sub_run["Base Variable"] == var]
            if sub.empty:
                continue

            # Split into a "line-like" and "marker-like" part based purely on sampling frequency.
            # NOTE: This intentionally ignores any 'Source' column (even if present).
            frequent = is_frequent_timeseries(sub["Time [h]"])
            sub_line = sub.sort_values("Time [h]") if frequent else sub.iloc[0:0]
            sub_mark = sub.sort_values("Time [h]") if not frequent else sub.iloc[0:0]

            # LINE-LIKE
            if not sub_line.empty:
                y = sub_line["Value"]
                mask = y.notna() & (y != 0)
                if mask.any():
                    pos = y[mask][y[mask] > 0]
                    if not pos.empty:
                        min_pos = min(min_pos, float(pos.min()))
                (ln,) = ax.plot(
                    sub_line["Time [h]"][mask],
                    y[mask],
                    linestyle=ls,
                    color=color,
                    label=label_txt,
                    alpha=alpha,
                    linewidth=lw,
                    zorder=zorder,
                )
                if store_run_id_in_gid:
                    ln.set_gid(rid)
                gave_label = True

            # MARKER-LIKE
            if not sub_mark.empty:
                y2 = sub_mark["Value"]
                mask2 = y2.notna() & (y2 != 0)
                if mask2.any():
                    offline_present = True
                    pos2 = y2[mask2][y2[mask2] > 0]
                    if not pos2.empty:
                        min_pos = min(min_pos, float(pos2.min()))
                (ln2,) = ax.plot(
                    sub_mark["Time [h]"][mask2],
                    y2[mask2],
                    linestyle="--",
                    marker=mk,
                    color=color,
                    label=(label_txt if not gave_label else "_nolegend_"),
                    alpha=alpha,
                    linewidth=lw,
                    zorder=zorder,
                )
                if store_run_id_in_gid:
                    ln2.set_gid(rid)

        # Apply y-limits
        if not user_auto:
            bottom = user_ymin
            top = user_ymax

            if force0:
                if scale == "log":
                    bottom = min_pos if min_pos != float("inf") else 1e-6
                else:
                    bottom = 0.0

            if scale == "log" and bottom is not None and bottom <= 0:
                bottom = min_pos if min_pos != float("inf") else 1e-6

            if bottom is not None or top is not None:
                ax.set_ylim(bottom=bottom, top=top)
        else:
            if force0:
                if scale == "log":
                    bottom = min_pos if min_pos != float("inf") else 1e-6
                    ax.set_ylim(bottom=bottom)
                else:
                    ymin, ymax = ax.get_ylim()
                    if ymax <= 0:
                        ymax = 1
                    ax.set_ylim(bottom=0, top=ymax)
            else:
                if offline_present and scale != "log":
                    ymin, ymax = ax.get_ylim()
                    if ymax <= 0:
                        ymax = 1
                    ax.set_ylim(bottom=0, top=ymax)

    # Legend
    handles, labels = host.get_legend_handles_labels()
    if handles and show_legend:
        if legend_outside_left:
            host.legend(
                handles, labels,
                loc="upper right",
                bbox_to_anchor=(-0.22, 1.0),
                borderaxespad=0.0,
                frameon=True,
            )
        else:
            host.legend(handles, labels, loc="best", frameon=True)

    return fig
