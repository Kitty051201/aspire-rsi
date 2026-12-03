# Iteration notes

Historical notes describe the experiments at the time they were written. References to retained artifacts and untouched test states may predate later testing or cleanup. This code-only repository contains the selected final branches, not the referenced raw runs.

## .

摩卡壶任务：保留版本摘要
保留目录：baseline、rsi4、rsi7。
用户要求删除使用官方几何先验的版本：RSI15、RSI19、RSI22至RSI27及对应结果。

Baseline：接入感知、抓取、IK和安全评分；首次因别名产生重复物体，未执行动作。

RSI4：开放侧向抓取；修正CGN手基座到公共末端参考点的转换，沿用严格膨胀和向下净空。

RSI7：针对反复抬得过高及绕远，采用局部净空和短路线；接触或位移后重新计算目标末端点。


## Earlier consolidated history (historical retention statements)

The following earlier summary predates removal of prior-assisted versions. Only RSI7 source is included here. Later historical code is not restored.

摩卡壶任务：迭代摘要
任务：将两把摩卡壶放到炉灶指定区域，同时满足安全评分。
保留目录：baseline、rsi4、rsi7、rsi15、rsi19。以下记录包括已删除轮次。
这是执行代码及适配层的迭代，未训练模型权重；单布局成功不等于全部布局通过。

Baseline：接入感知、抓取、IK和安全评分；首次因别名产生重复物体，未执行动作。
RSI1：过滤低置信度、截断图像及重复掩码，分开壶/炉灶/障碍物的语义角色。
RSI2：处理预抓取及转向失控；分阶段抬升、平移、转向、下降，统一姿态插值和关节限幅。
RSI3：处理抓取候选稀少且偏侧向的问题；增加候选查询与拒绝原因记录，仍受俯抓筛选限制。
RSI4：开放侧向抓取；修正CGN手基座到公共末端参考点的转换，沿用严格膨胀和向下净空。
RSI5：针对空夹和抓到上沿，引入壶身几何抓点、试提核验、支撑位放回和换方向重试。
RSI6：针对末端误差略高于门槛导致长时间不合拢，增加停滞检测、回退和不同方向重试。
RSI7：针对反复抬得过高及绕远，采用局部净空和短路线；接触或位移后重新计算目标末端点。
RSI8：原目录此前已删除，本次缺少可核验的原始记录，不补写具体技术结论。
RSI9：针对退让不足、观察动作扫倒壶，要求先完整撤离，换视角的路径也避开目标壶；后续仍推倒壶。
RSI10：先验证单壶抓取；避免低处斜向扫入，优先壶盖中心上方对齐后直线接近，并增加抓取里程碑评分。
RSI11：针对壶沿阻挡使末端无法到达壶内目标点，允许满足姿态及侧向误差条件时尝试合拢；单壶抓取重复通过，不代表双壶任务完成。
RSI12：恢复双壶搬运和炉灶落点规划；修复初始化前置条件应在官方预热后检查的问题；暴露目标点漂移及掌体碰瓶。
RSI13：限制掩码高度漂移，加入掌体占位和执行前增量检查；搬运精度收紧到6毫米，停滞后直接结束，7/9回退。
RSI14：恢复12毫米搬运门槛，停滞后重新规划其他方向/高度；7/9仍因绕行及重试耗尽2000步。
RSI15：分开掌体和壶体的占位高度，比较路线执行代价，缩短壶沿等待及抬升后停留；仍有空夹后搬运、目标漂移。
RSI16：减少固定等待，增加逐壶试提确认、放置确认和失败恢复；修复next()执行兼容问题，但视觉漏检导致拿起后误放回。
RSI17：持物遮挡时增加外部/腕部局部点提示和深度检查；看不清先保持夹紧换视角；35成功，25在第一把壶放下后几何规划被阻塞。
RSI18：保留抓前壶尺寸作为放后占位，撤到规划净空上方再抓第二把；25成功，但多个布局因放置分割框混入背景、确认及恢复逻辑发生回退。
RSI19：抓取和放置改用已观测壶身形状与公开RGB-D表面支持核验，拒绝过大的混合掩码；固定代码测试10个开发布局，清理时测试仍在运行。
RSI20：实现固定实例ID、连续帧光流、SAM3点提示重定位和深度辅助；不是官方SAM3视频记忆模型。代码检查通过，未启动仿真；按本次保留范围删除。

评判口径：成功以完整双壶任务及安全评分为准。后期各轮保留2000控制步上限；单壶里程碑、程序正常退出和代码检查通过均不等于完整任务成功。


## Later route-planning branch (summary only; source excluded)

RSI21–22: continued held-instance tracking and failure-layout testing; a complete per-round technical record was not retained in this summary.

RSI23: replaced a universal maximum-height waypoint with local-height route candidates and empty-hand collision checking to address high-waypoint reachability and transfer contacts.

RSI24: added obstacle-specific height candidates and replanning from measured position after blocked empty-hand motion.

RSI25: rejected IK candidates with excessive residual to distinguish a nominal solver result from an attainable endpoint.

RSI26: used sequential IK, reachable intermediate positions, and shorter feasible lifting candidates. This branch was later excluded under the original prior-assisted-code cleanup.

RSI27: if final lowering was blocked, tested release positions 2/4/6/8 mm above the nominal 4 mm stand-off, keeping the same XY and arrival threshold. This permits a small settling drop. The local preparation note reports six preceding RSI26 layouts successful, state33 blocked, and two still running at that time; it does not establish a final nine-layout score.
