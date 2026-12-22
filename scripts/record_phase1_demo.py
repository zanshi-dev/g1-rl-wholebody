#!/usr/bin/env python3
"""Render the Chinese interview cut from the audited MuJoCo scenarios."""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat


ROOT = Path(__file__).resolve().parents[1]
ABLATION = ROOT / "artifacts/phase1b/final_ablation"
AUDIT = ROOT / "artifacts/v1_release/cpp_closed_loop"
OUT = ROOT / "media/v1"
MAIN = "g1_wbc_demo_interview_cn.mp4"
CHARTS = ("learning_efficiency_cn.png", "per_action_errors_cn.png", "perturbation_robustness_cn.png")
SIZE = (1280, 720)
BG, WHITE, MUTED, MINT, AMBER = "#131c2b", "#f5f7fa", "#b7c8dd", "#83ead1", "#ffbe85"
SAMPLERS = {"uniform": "均匀采样", "adaptive": "自适应采样"}
CONDITIONS = {"nominal": "无扰动工况", "perturbed": "扰动工况"}
ACTIONS = {"walk_natural": "行走", "turn_180": "转身", "squat_stand": "下蹲",
           "single_leg_dynamic": "单腿支撑", "lunge_shift": "弓步"}
WORLD_MPKPE = "世界坐标系 MPKPE"
PHYSICS_HZ, POLICY_HZ = 500, 50
EXPONENT = re.compile(r"([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)")
SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
BASELINE = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
# Keep the native state, blend progress and simulation clock. The second line uses internal clip IDs.
HUD_CROP = "crop=600:38:0:0"
ENCODING = (
    "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-maxrate", "2800k",
    "-bufsize", "2800k", "-threads", "2", "-pix_fmt", "yuv420p", "-g", "100",
    "-r", "50", "-video_track_timescale", "50000",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(name):
    with (ABLATION / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def ffmpeg(*args, cwd=ROOT):
    subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-filter_threads", "2", "-filter_complex_threads", "2", *map(str, args),
    ], cwd=cwd, check=True)


def probe(path):
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height,pix_fmt,sample_aspect_ratio,r_frame_rate,nb_frames,duration",
        "-of", "json", str(path),
    ])
    stream, = json.loads(data)["streams"]
    return stream


def check_media(path, size, codec, duration, fps, byte_limit=None):
    data = probe(path)
    width, height = size
    expected_frames = int(duration * fps)
    actual = (data["width"], data["height"], data["codec_name"], Fraction(data["duration"]),
              int(data["nb_frames"]))
    if actual != (width, height, codec, duration, expected_frames):
        raise ValueError(f"Unexpected media format for {path.name}: {data}")
    if codec == "h264":
        if (data["pix_fmt"], data["sample_aspect_ratio"], Fraction(data["r_frame_rate"])) != ("yuv420p", "1:1", fps):
            raise ValueError(f"Unexpected H.264 stream: {data}")
    length = path.stat().st_size
    if byte_limit is not None and length >= byte_limit:
        raise ValueError(f"{path.name} exceeds the {byte_limit}-byte cap: {length}")
    print(f"{path.name}  {width}x{height}  {duration}s  {expected_frames} frames  {float(fps):g} fps  {length:,} bytes", flush=True)


def record(binary, scratch, name):
    expected = read_json(AUDIT / f"{name}.json")
    source = expected["inputs"]
    raw = scratch / f"raw_{name}.mp4"
    report = scratch / f"raw_{name}.json"
    subprocess_args = [
        binary, "--model", source["scene"], "--loco-policy", source["loco_policy"],
        "--loco-config", source["loco_config"], "--motion-policy", source["motion_policy"],
        "--motion-config", source["motion_config"], "--duration", str(expected["requested_duration_s"]),
        "--blend-steps", str(expected["blend_steps"]), "--phase-match-window", str(expected["phase_match_window"]),
        "--entry-max-joint-err", str(expected["entry_max_joint_err_rad"]),
        "--cmd-script", source["command_script"], "--record", raw, "--json-out", report,
    ]
    for clip, path in source["motions"].items():
        subprocess_args.extend(("--motion", f"{clip}={path}"))
    if expected["entry_gate"]:
        subprocess_args.append("--entry-gate")
    print(f"Recording {name}", flush=True)
    log = scratch / f"raw_{name}.log"
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.run(subprocess_args, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
    allowed = 2 if expected["termination_reason"] == "fall_detected" else 0
    if process.returncode != allowed or not report.is_file():
        raise RuntimeError(f"{name} returned {process.returncode}, expected {allowed}\n{log.read_text()[-1600:]}")
    actual = read_json(report)
    for key in ("survived_s", "termination_reason", "final_state", "completed_motions", "entry_diagnostics"):
        if actual[key] != expected[key]:
            raise ValueError(f"{name} recording diverged from the audit in {key}")
    stream = probe(raw)
    if (stream["width"], stream["height"], Fraction(stream["r_frame_rate"]), int(stream["nb_frames"])) != (
        *SIZE, 50, expected["requested_duration_s"] * 50
    ):
        raise ValueError(f"Unexpected raw recording format: {stream}")
    return raw, expected


def font_file(style):
    family, path, index = subprocess.check_output([
        "fc-match", "-f", "%{family[0]}\n%{file}\n%{index}", f"Noto Sans CJK SC:style={style}",
    ], text=True).splitlines()
    if family != "Noto Sans CJK SC":
        raise RuntimeError("Install fonts-noto-cjk to render Chinese captions")
    return path, int(index)


class Cards:
    def __init__(self):
        self.faces = {style: font_file(style) for style in ("Regular", "Bold")}

    def label(self, draw, at, text, size=23, color=WHITE, bold=False, max_width=None):
        path, index = self.faces["Bold" if bold else "Regular"]
        font = ImageFont.truetype(path, size, index=index)
        runs = []
        for part in filter(None, EXPONENT.split(text)):
            if EXPONENT.fullmatch(part):
                # Some Noto Sans CJK SC builds lack superscripts. Raise digits from the same font.
                runs.append((part.translate(BASELINE), font.font_variant(size=round(size * .65)), round(size * .38)))
            else:
                runs.append((part, font, 0))
        x, y = at
        limit = max_width if max_width is not None else SIZE[0] - x - 24
        widths = [draw.textlength(part, font=face) for part, face, _ in runs]
        if sum(widths) > limit:
            raise ValueError(f"Caption overflows its column: {text}")
        boxes = [draw.textbbox((0, -rise), part, font=face, anchor="ls") for part, face, rise in runs]
        baseline = y - min(box[1] for box in boxes)
        if baseline + max(box[3] for box in boxes) > SIZE[1]:
            raise ValueError(f"Caption overflows the canvas: {text}")
        for (part, face, rise), width in zip(runs, widths):
            draw.text((x, baseline - rise), part, fill=color, font=face, anchor="ls")
            x += width

    def title(self, target, kicker, title, lines, notes=()):
        image = Image.new("RGB", SIZE, BG)
        draw = ImageDraw.Draw(image)
        draw.rectangle((48, 110, 55, 578), fill=MINT)
        self.label(draw, (88, 122), kicker, 27, MINT, True)
        self.label(draw, (88, 194), title, 52, WHITE, True)
        for i, line in enumerate(lines):
            self.label(draw, (91, 301 + 53 * i), line, 27, WHITE)
        for i, note in enumerate(notes):
            self.label(draw, (91, 486 + 47 * i), note, 24, MUTED)
        image.save(target)

    def scene(self, target, title, detail, left=None, right=None):
        image = Image.new("RGBA", SIZE, BG)
        draw = ImageDraw.Draw(image)
        self.label(draw, (28, 24), title, 28, WHITE, True)
        if left is None:
            draw.rectangle((0, 68, 1279, 607), fill=(0, 0, 0, 0))
            self.label(draw, (32, 636), detail[0], 25, MINT, True)
            self.label(draw, (32, 676), detail[1], 21, MUTED)
        else:
            for x in (0, 640):
                draw.rectangle((x, 135, x + 639, 494), fill=(0, 0, 0, 0))
            draw.rectangle((638, 135, 641, 494), fill=BG)
            for x, labels, color in ((24, left, MINT), (664, right, AMBER)):
                self.label(draw, (x, 89), labels[0], 24, color, True, max_width=584)
                self.label(draw, (x, 522), labels[1], 21, WHITE, max_width=584)
            draw.line((24, 572, 1256, 572), fill="#39516a", width=2)
            self.label(draw, (24, 599), detail[0], 23, MINT, True)
            self.label(draw, (24, 644), detail[1], 21, MUTED)
        image.save(target)

    def chart(self, target, title, chart, lines):
        image = Image.new("RGB", SIZE, BG)
        draw = ImageDraw.Draw(image)
        self.label(draw, (28, 23), title, 29, WHITE, True)
        with Image.open(chart) as image_file:
            figure = ImageOps.contain(image_file.convert("RGB"), (1216, 524), Image.Resampling.LANCZOS)
        image.paste(figure, ((SIZE[0] - figure.width) // 2, 65 + (524 - figure.height) // 2))
        for i, line in enumerate(lines):
            self.label(draw, (32, 613 + 41 * i), line, 21, (MINT, MUTED)[i], i == 0)
        image.save(target)


def still(source, target, duration):
    ffmpeg("-loop", "1", "-framerate", "50", "-i", source, "-vf", "setsar=1",
           "-frames:v", duration * 50, *ENCODING, target)


def frame_slice(source, start, duration):
    return ("-ss", str(start), "-t", str(duration), "-i", source)


def caption(source, start, duration, overlay, target):
    scene = (
        f"[0:v]setpts=PTS-STARTPTS,split[wide][h];[wide]crop=1280:540:0:76,pad=1280:720:0:68[view];"
        f"[h]{HUD_CROP}[hud];[view][hud]overlay=10:78[scene];[scene][1:v]overlay,setsar=1"
    )
    ffmpeg(*frame_slice(source, start, duration), "-i", overlay, "-filter_complex", scene,
           "-frames:v", round(duration * 50), *ENCODING, target)


def panel(index):
    return (
        f"[{index}:v]setpts=PTS-STARTPTS,split[v{index}][h{index}];"
        f"[v{index}]crop=960:540:160:76,scale=640:360[s{index}];"
        f"[h{index}]{HUD_CROP},scale=480:30[hud{index}];[s{index}][hud{index}]overlay=8:8[p{index}]"
    )


def pair(left, right, start, duration, overlay, target):
    layout = (
        f"{panel(0)};{panel(1)};[p0][p1]hstack=shortest=1,"
        "pad=1280:720:0:135[scene];[scene][2:v]overlay,setsar=1"
    )
    ffmpeg(*frame_slice(left, start, duration), *frame_slice(right, start, duration),
           "-i", overlay, "-filter_complex", layout, "-frames:v", round(duration * 50), *ENCODING, target)


def draw_charts(scratch, rows, checkpoints, steps, faces):
    from fontTools.ttLib import TTFont
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    # Register the Simplified Chinese face, instead of Matplotlib's default face of the TTC.
    for style, (path, index) in faces.items():
        font_path = scratch / f"noto-sc-{style}.otf"
        with TTFont(path, fontNumber=index) as font:
            font.save(font_path)
        font_manager.fontManager.addfont(font_path)
    family = font_manager.FontProperties(fname=scratch / "noto-sc-Regular.otf").get_name()
    plt.rcParams.update({
        "font.family": family, "font.size": 13, "figure.facecolor": BG,
        "axes.facecolor": "#172338", "axes.edgecolor": "#50627a",
        "axes.labelcolor": WHITE, "axes.titlecolor": WHITE, "text.color": WHITE,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": "#5c708b",
        "grid.alpha": 0.35, "axes.unicode_minus": False, "savefig.facecolor": BG,
    })
    colors = dict(zip(SAMPLERS, (MINT, AMBER)))
    markers = dict(zip(SAMPLERS, ("o", "s")))
    trial_budget = [steps[i] / 1e6 for i in checkpoints]
    final = checkpoints[-1]

    def figure(title, shape, **kwargs):
        fig, axes = plt.subplots(*shape, figsize=(12.16, 5.24), dpi=100, **kwargs)
        fig.suptitle(title, fontsize=23, fontweight="bold", y=0.98)
        fig.subplots_adjust(left=.11, right=.985, top=.82, bottom=.21 if shape[0] > 1 else .22,
                            wspace=.17, hspace=.25)
        for axis in axes.flat:
            axis.set_axisbelow(True)
            axis.grid(axis="y")
            axis.spines[["top", "right"]].set_visible(False)
        return fig, axes

    def save(fig, path, lines=False):
        handles = [
            Line2D([], [], color=colors[name], marker=markers[name], lw=2.2, label=label)
            if lines else Patch(facecolor=colors[name], label=label)
            for name, label in SAMPLERS.items()
        ]
        fig.legend(handles=handles, loc="lower center", ncols=2, frameon=False, fontsize=14)
        fig.savefig(scratch / path, dpi=100)
        plt.close(fig)

    fig, axes = figure("相同训练步数下的学习效率对比", (2, 2), sharex=True, sharey="row")
    for col, (condition, title) in enumerate(CONDITIONS.items()):
        axes[0, col].set_title(title)
        for row, metric in enumerate(("completed", "world_mpkpe_mean_mm")):
            axis = axes[row, col]
            for name in SAMPLERS:
                axis.plot(trial_budget, [float(rows[name, step, "ALL", condition][metric]) for step in checkpoints],
                          color=colors[name], marker=markers[name], linewidth=2.2, markersize=6)
            axis.set_xticks(trial_budget, [f"{step:.1f}" for step in trial_budget])
            if row == 0:
                axis.set_ylim(.70, 1.03)
                axis.set_yticks([.75, .85, .95, 1])
                axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            else:
                axis.set_xlabel("环境交互步数（百万）")
    axes[0, 0].set_ylabel("完整轨迹成功率")
    axes[1, 0].set_ylabel(f"{WORLD_MPKPE}（mm）")
    save(fig, CHARTS[0], lines=True)

    def bars(axis, metric, condition, delta=False):
        for offset, name in zip((-.18, .18), SAMPLERS):
            values = [float(rows[name, final, clip, condition][metric]) for clip in ACTIONS]
            if delta:
                values = [value - float(rows[name, final, clip, "nominal"][metric])
                          for value, clip in zip(values, ACTIONS)]
            axis.bar([x + offset for x in range(len(ACTIONS))], values, width=.34, color=colors[name])
        axis.set_xticks(range(len(ACTIONS)), ACTIONS.values())
        if delta:
            axis.axhline(0, color=MUTED, linewidth=1)

    fig, axes = figure("最终模型的各动作跟踪误差", (2, 2), sharex=True, sharey="row")
    for col, (condition, title) in enumerate(CONDITIONS.items()):
        axes[0, col].set_title(title)
        for row, metric in enumerate(("world_mpkpe_mean_mm", "mpkpe_mean_mm")):
            bars(axes[row, col], metric, condition)
    axes[0, 0].set_ylabel(f"{WORLD_MPKPE}（mm）")
    axes[1, 0].set_ylabel("R-MPKPE（mm）")
    save(fig, CHARTS[1])

    fig, axes = figure("初始姿态扰动对跟踪误差的影响", (1, 2), squeeze=False)
    for axis, metric, title in zip(axes.flat, ("world_mpkpe_mean_mm", "mpkpe_mean_mm"),
                                   (WORLD_MPKPE, "R-MPKPE")):
        bars(axis, metric, "perturbed", delta=True)
        axis.set_title(title)
        axis.set_ylabel("误差变化（mm）")
    save(fig, CHARTS[2])


def scientific(value):
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"{mantissa}×10{str(int(exponent)).translate(SUPERSCRIPT)}"


def ablation(scratch, cards):
    rows = {(r["sampler"], int(r["checkpoint"]), r["clip_id"], r["condition"]): r
            for r in csv_rows("checkpoint_summary.csv")}
    telemetry = csv_rows("training_telemetry.csv")
    counters = {(r["sampler"], int(r["iteration"])): int(r["environment_steps"]) for r in telemetry}
    checkpoints = sorted({key[1] for key in rows})
    steps = {n: counters["uniform", n] for n in checkpoints}
    if any(counters["adaptive", n] != steps[n] for n in checkpoints):
        raise ValueError("Training budgets differ at paired checkpoints")
    trials = len(csv_rows("trials.csv"))
    total = sum(int(row["trials"]) for (name, n, clip, condition), row in rows.items() if clip == "ALL")
    if trials != total:
        raise ValueError("Trial count disagrees with the summary")
    draw_charts(scratch, rows, checkpoints, steps, cards.faces)
    final, middle = checkpoints[-1], checkpoints[len(checkpoints) // 2]
    baseline = rows["uniform", final, "ALL", "nominal"]
    def perturbed(name, checkpoint=final, clip="ALL"):
        return rows[name, checkpoint, clip, "perturbed"]

    u, a = (perturbed(name) for name in SAMPLERS)
    mid_u, mid_a = (perturbed(name, middle) for name in SAMPLERS)
    u_leg, a_leg = (perturbed(name, clip="single_leg_dynamic") for name in SAMPLERS)

    def count(row):
        return f"{row['completed_trials']}/{row['trials']}"

    notes = (
        (f"每组训练 {final + 1:,} 轮 · 每个检查点每组无扰动 {baseline['trials']} 次、扰动 {u['trials']} 次",
         f"约 {steps[middle] / 1e8:.2f} 亿步时，扰动成功数为自适应采样 {count(mid_a)}、均匀采样 {count(mid_u)}"),
        (f"最终扰动工况下，均匀采样世界坐标系 MPKPE 较低（{float(u['world_mpkpe_mean_mm']):.2f} 对 {float(a['world_mpkpe_mean_mm']):.2f} mm）",
         f"自适应采样的单腿支撑刚体角速度 RMSE 较低（{float(a_leg['body_ang_vel_rmse_rads']):.3f} 对 {float(u_leg['body_ang_vel_rmse_rads']):.3f} rad/s）"),
        ("误差变化为扰动工况减去无扰动工况 · 扰动包括初始位置和偏航角",
         f"最终扰动通过数为均匀采样 {count(u)}、自适应采样 {count(a)}。结合全局误差，选用均匀采样跟踪策略。"),
    )
    return trials, notes


def make_edit(scratch, cards, sources, trials, notes):
    squat, single, walk, hard, gated, forced = sources
    parity = read_json(AUDIT / "parity.json")
    seed = read_json(ABLATION / "contract_audit.json")["seed"]
    overlay = scratch / "overlay.png"
    segments = []

    def segment():
        target = scratch / f"segment_{len(segments):02d}.mp4"
        segments.append(target)
        return target

    cards.title(overlay, "MuJoCo 仿真", "Unitree G1 人形机器人全身运动控制", (
        "273D 本体观测 · 全身动作跟踪",
        f"C++17 · 多策略切换 · {PHYSICS_HZ} Hz 底层控制",
        f"策略推理 {POLICY_HZ} Hz",
    ))
    still(overlay, segment(), 2)

    skills = ("下蹲起立（IK 参考动作）", "动态单腿支撑", "行走相位匹配与动作切换")
    for (source, run), name, start in zip((squat, single, walk), skills, (1.8, 2.5, 1.8)):
        cut_in, cut_out = run["transitions"]
        walk_vx = run["post_return_metrics"]["post_return_mean_vx_mps"]
        peak = " / ".join(f"{item['peak_torque_rate_rms_nms']:,.1f}" for item in (cut_in, cut_out))
        mix = run["blend_steps"]
        cards.scene(overlay, "01 / 多技能动作跟踪与策略切换", (
            f"{name}   ·   {mix} 步余弦混合（{mix / PHYSICS_HZ:.2f} s）",
            f"切入 / 切回峰值力矩变化率 {peak} N·m/s   |   切回行走策略后的平均速度 {walk_vx:.3f} m/s",
        ))
        caption(source, start, 8, overlay, segment())

    hard_walk = read_json(AUDIT / "walk_natural_vx09_phase40_blend0.json")
    turn_blend = read_json(AUDIT / "turn_180_settled_blend120.json")
    turn_hard = read_json(AUDIT / "turn_180_settled_blend0.json")
    hard_sat, blended_sat = (run["transitions"][1]["peak_torque_sat_ratio"] for run in (hard_walk, walk[1]))
    cards.scene(overlay, "02 / 策略切换平滑性对比", (
        f"自然步态跟踪切回时，力矩饱和关节占比峰值  {hard_sat:.2%} → {blended_sat:.2%}",
        f"180°转身中，混合切换在 {turn_blend['survived_s']:.3f} s 跌倒，直接切换完成 {turn_hard['completed_motions']} 次测试。",
    ), left=(f"{single[1]['blend_steps']} 步余弦混合",
             f"完成动作并自动切回行走策略，续行 {single[1]['post_return_metrics']['post_return_walk_s']:.2f} s"),
       right=("直接切换", f"{hard[1]['survived_s']:.3f} s 跌倒，进入 E_STOP"))
    pair(single[0], hard[0], 1, 10, overlay, segment())

    for chart, lines in zip(CHARTS, notes):
        cards.chart(overlay, "03 / 训练策略消融", scratch / chart, lines)
        still(overlay, segment(), 4)

    gate = gated[1]
    error = gate["entry_diagnostics"][0]["entry_joint_max_rad"]
    cards.scene(overlay, "04 / 动作切换准入检测", (
        f"弓步重心转移 · 相同初始状态 · 最大关节角误差 {error:.4f} rad · 准入阈值 {gate['entry_max_joint_err_rad']:.2f} rad",
        "本次对照验证超阈值拒切机制，强制切换组未完成弓步动作。",
    ), left=("启用准入检测", f"拒绝切换，保持原策略，{gate['survived_s']:g} s 内未跌倒"),
       right=("关闭准入检测", f"强制切换后在 {forced[1]['survived_s']:.3f} s 跌倒，进入 E_STOP"))
    pair(gated[0], forced[0], 1.5, 8, overlay, segment())

    obs = scientific(parity["observation_max_abs_error"])
    act = scientific(parity["action_max_abs_error"])
    cards.title(overlay, "实验结果", "项目成果与实验验证", (
        f"273D 本体观测 · {PHYSICS_HZ} Hz 底层控制 · {trials} 次消融评估",
        "多技能动作跟踪 · 平滑切换 · 准入检测",
        f"跨语言一致性最大绝对误差  观测 {obs}  /  动作 {act}",
    ), notes=(
        f"单随机种子 {seed} · MuJoCo 仿真 · 未进行真机验证",
        f"下蹲采用 IK 参考，尚未在统一配置下完成全部 {len(parity['clips'])} 种动作的闭环验证。",
    ))
    still(overlay, segment(), 4)
    concat = scratch / "segments.txt"
    concat.write_text("".join(f"file '{path.name}'\n" for path in segments), encoding="utf-8")
    ffmpeg("-f", "concat", "-safe", "1", "-i", concat.name, "-c", "copy", "-movflags", "+faststart",
           MAIN, cwd=scratch)
    check_media(scratch / MAIN, SIZE, "h264", 60, 50, 25_000_000)


def extract_checks(scratch, qa_dir):
    qa_dir.mkdir(parents=True, exist_ok=True)
    for seconds in (1, 4.5, 14, 23, 29, 35.5, 38, 42, 46, 49.5, 51, 55.5, 58):
        frame = qa_dir / f"interview_{seconds:05.2f}.png"
        ffmpeg("-ss", f"{seconds:.2f}", "-i", scratch / MAIN, "-frames:v", "1", frame)
        with Image.open(frame) as image:
            gray = image.convert("L")
            lo, hi = gray.getextrema()
            if hi - lo < 30 or ImageStat.Stat(gray).mean[0] < 10:
                raise ValueError(f"Blank verification frame: {frame}")
    print(f"Verification frames: {qa_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "deploy_cpp/build/g1_wbc_sim")
    parser.add_argument("--qa-dir", type=Path, help="keep extracted verification frames in a temporary directory")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    for utility in ("ffmpeg", "ffprobe", "fc-match"):
        if shutil.which(utility) is None:
            parser.error(f"{utility} is required")
    cards = Cards()
    scenarios = ("squat_stand_settled_blend120", "single_leg_dynamic_settled_blend120",
                 "walk_natural_vx09_phase40_blend120", "single_leg_dynamic_settled_blend0",
                 "lunge_shift_static_gate_blend120", "lunge_shift_static_forced_blend120")
    with TemporaryDirectory(prefix="g1-phase1-demo-") as directory:
        scratch = Path(directory)
        trials, notes = ablation(scratch, cards)
        sources = [record(binary, scratch, name) for name in scenarios]
        make_edit(scratch, cards, sources, trials, notes)
        extract_checks(scratch, args.qa_dir or scratch / "frames")
        OUT.mkdir(parents=True, exist_ok=True)
        for name in (MAIN, *CHARTS):
            shutil.move(scratch / name, OUT / name)


if __name__ == "__main__":
    main()
