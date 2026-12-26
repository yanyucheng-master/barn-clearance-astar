# 基于间隙感知A*的移动机器人高密度障碍环境分层路径规划仿真研究

《科技论文写作与学术道德规范》课程论文的仿真代码、地图数据、逐回合结果和插图。

[论文公开版（PDF）](paper.pdf) · [逐回合记录](results/episodes.csv) · [汇总表](results/summary.csv) · [配对检验](results/paired_tests.csv)

## 复现

需要 Python 3.10 及以上版本。整个流程只用 CPU，不需要 GPU、ROS 或 Gazebo。

```bash
pip install -r requirements.txt
python tools/tune.py      # 在 30 张调参地图上为每种方法选参数 -> results/tuned_params.json
python run_all.py         # 11 种方法 × 270 张测试地图           -> results/episodes.csv
python analyze.py         # 汇总表、统计检验和图                 -> results/*.csv, figures/*.png
python tools/diagnose_failures.py   # A*+DWA 失败回合的停止原因     -> results/failure_diagnosis.csv
```

`tools/tune.py` 支持可选参数 `--reuse=DWA,APF,A*+PP`：直接读取 `results/tuning/` 中已有的调参结果，不再重新搜索。只有当这些方法的代码没有改动时才能使用，使用情况会记录在 `tuned_params.json` 的 `_meta` 字段中（本仓库的最终参数即由已有的调参表汇总而来）。不加这个参数时，所有方法都会完整重新调参。

仿真没有随机因素，在同一运行环境中用同一版本代码重跑，可得到逐回合相同的结果；只有 `cpu_ms_per_step` 这一列与机器性能有关。2 核 CPU 上完整测试约需 17 min，完整调参约需 1 h 以上。

结果对应的代码指纹（`results/run_meta.json` 中的 `code_hash`）为 `90e0dccb41f84093`，由 `sim/experiment.py` 中的 `code_hash()` 计算。为保持指纹不变，`sim/config.py` 中的注释保留了开发时的原文；其中标注 "to be verified" 的 Jackal 外形尺寸（0.508 m × 0.430 m）已对照 Clearpath 官方规格页核实。

## 数据

`data/barn_maps.npz` 由 `tools/extract_barn.py` 从 BARN 基准提取，包含 300 张地图的圆柱障碍坐标、起点和终点，以及参考路径长度。原始数据来自 https://github.com/Daffan/the-barn-challenge ，固定在提交 `bf5a226f6088ec96bf0d2dbee3253a8ea6119b83`，采用 MIT 许可证（Copyright (c) 2022 Zifan Xu），许可证原文见 `data/LICENSE-BARN.txt`。本仿真沿用官方的 1 m 到达半径、100 s 时限和得分公式。

## 复现时需要注意的细节

- **计时起点**　论文第 2.1 节所说的“一致”仅限于上述设置和起终点等参数。[官方评测脚本](https://github.com/Daffan/the-barn-challenge/blob/bf5a226f6088ec96bf0d2dbee3253a8ea6119b83/run.py#L133-L151) 在机器人离开起点约 0.1 m 后开始计时。[本仿真](sim/episode.py) 从第一个控制周期开始计时。文中用时和得分用于同一仿真环境内的比较。
- **失败诊断**　论文附录的三条命令用于调参、测试和分析。另运行 `python tools/diagnose_failures.py` 可生成第 4.6 节所用的诊断表。第 238 号地图中的 `max_forward_v = -1` 表示没有可行采样速度。
- **配对统计**　完整方法和 A*+DWA 的 270 对得分中有 15 对差值非零。平均得分是描述性统计。Wilcoxon 符号秩检验使用逐地图的配对差值，报告的 p 值未做多重比较校正。表 2 的 4 次碰撞来自 2 张地图，统计范围是该表的 8 种路径跟踪变体。
- **参考资料**　论文文献 [19] 的旋转控制器参数可查阅 [Nav2 官方仓库](https://github.com/ros-navigation/navigation2/blob/main/nav2_rotation_shim_controller/README.md)。

## 实验设计要点

- 地图划分：编号能被 10 整除的 30 张地图只用于调参，其余 270 张只用于测试，两者不交叉。
- 机器人模型：二维差速运动学，矩形车身，参数见 `sim/config.py`；碰撞按车身矩形与圆柱是否相交判定。
- 感知模型：270° 激光雷达，机器人只知道已经被激光扫到过的障碍物，未知区域按"可通行"处理。
- 对比方法：DWA、人工势场（APF）、A*+纯追踪、A*+DWA。凡是跟踪全局路径的 DWA 方法都带有"先转向"机制：路径朝向与车头偏差超过 45° 时先原地转向，参数参照 Nav2 RotationShimController 的文档。
- 本文方法由三部分组成：(a) 间隙感知 A*，(b) 按局部间隙自适应调整权重和限速的 DWA，(c) 脱困机制。另有六个消融变体：在完整方法中逐一去掉一个组件，以及在 A*+DWA 上逐一加入一个组件。

## 局限

这是二维运动学仿真，不涉及物理接触、打滑和传感器噪声，与 Gazebo 仿真或实车实验不等价，结论需要在更真实的条件下进一步检验。

## 目录

```
sim/            仿真器与各算法（config.py 集中存放全部参数）
tools/          数据提取、调参与失败诊断脚本
data/           BARN 地图数据
results/        原始结果与汇总表（论文中的实验结果数字都来自这里）
figures/        论文插图
```
