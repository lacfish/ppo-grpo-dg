## 实验：GRPO 与 GRPO + Score Centering比较

差值为 `GRPO+SC - GRPO`；正数偏向 GRPO+SC，负数偏向 GRPO。

| 任务族              |     GRPO |  GRPO+SC |      差值 |
| ------------------- | -------: | -------: | --------: |
| bandit              | 0.945952 | 0.945952 | +0.000000 |
| bandit_noise        | 0.558618 | 0.558618 | +0.000000 |
| bandit_scale        | 0.946022 | 0.946022 | +0.000000 |
| cartpole            | 0.702977 | 0.835594 | +0.132617 |
| cartpole_noise      | 0.641132 | 0.674036 | +0.032904 |
| cartpole_scale      | 0.691004 | 0.757181 | +0.066177 |
| cartpole_swingup    | 0.000000 | 0.000000 | +0.000000 |
| catch               | 0.723792 | 0.720917 | -0.002875 |
| catch_noise         | 0.139688 | 0.140362 | +0.000674 |
| catch_scale         | 0.721800 | 0.722008 | +0.000208 |
| deep_sea            | 0.000000 | 0.000000 | +0.000000 |
| deep_sea_stochastic | 0.000000 | 0.000000 | +0.000000 |
| discounting_chain   | 0.533600 | 0.561400 | +0.027800 |
| memory_len          | 0.043478 | 0.043478 | +0.000000 |
| memory_size         | 0.000000 | 0.000000 | +0.000000 |
| mnist               | 0.553167 | 0.546667 | -0.006500 |
| mnist_noise         | 0.228712 | 0.229272 | +0.000559 |
| mnist_scale         | 0.547261 | 0.545524 | -0.001738 |
| mountain_car        | 0.100000 | 0.100000 | +0.000000 |
| mountain_car_noise  | 0.100920 | 0.100546 | -0.000375 |
| mountain_car_scale  | 0.100000 | 0.100000 | +0.000000 |
| umbrella_distract   | 0.724638 | 0.782609 | +0.057971 |
| umbrella_length     | 0.260870 | 0.260870 | +0.000000 |


## GRPO 比较结论

### 得分明显上升的实验分析：
1. Cartpole/cartpole_scale：动作空间只有 向左/保持/向右，策略会快速形成在一定输入下对于某个动作的偏好，导致ratio过大超出clipping的阈值
2. discounting chain: 智能体不断拿到眼前小奖励，拿眼前奖励的动作概率快速上升触发clipping
3. umbrella distract: 只有带伞/不带伞两个动作，过程充满噪声，噪声的影响导致一个动作的概率快速上升导致clipping

## 总结
### 1. score centering适用情况
任务动作空间很小，训练过程的信号容易导致单个动作的概率快速上升触发clipping。
在一个batch的更新中，假如发生clipping，对于正 advantage 且 ratio 超过上界，或负 advantage 且 ratio 低于下界的样本，actor_loss变为一个常数 $A_t*(1+ϵ)$ 或是 $A_t*(1-ϵ)$ ，此时actor_loss求导为0，对梯度的贡献为0。这导致了该样本没有参与训练，旧策略采样出的样本和更新策略时的样本发生了mismatch。这样只保留部分动作的梯度会破坏 score function 原本的零均值性质,导致drift产生，score centering修正了这部分drift，导致表现提升。

### 2. score centering对GRPO与PPO的影响差异
原因是PPO和GRPO产生、利用Advantage的形式不同，导致GRPO产生的drift远大于PPO。PPO利用GAE，对于每一个时间步t产生独立的 $A_t$，大小和方向都不同，这导致clipping后产生的drift较小。然而GRPO对于每一条轨迹产生统一的advantage，这导致产生的drift相互叠加放大。因此score centering的修正对GRPO更有作用
