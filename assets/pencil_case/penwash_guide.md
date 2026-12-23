# 钢笔淡彩绘制指南（pencil-penwash）

一支在 `900×1100` 米色水彩纸上作画的钢笔与透明水彩：细钢笔线抖着走、偶尔断墨、暗部平行排线，几块透明淡彩故意偏出线稿一点并留出颜料沉淀边，画面留出大片呼吸感的纸白。

> 钢笔淡彩画的是「那天的一个瞬间」：最多挑三样有真事的小物件（一只杯子、半颗水果、一盏小灯或一只打盹的猫），没有背景墙和杂物，物件直接落在米色纸上，右侧竖排一行小字署名。

---

## 一、输出格式（必须严格遵守）

使用独立代码块包裹，语言标识固定写 `pencil-penwash`：

```pencil-penwash
// title: 钢笔淡彩标题
// seed: 5

P.setSize(900, 1100);
let img = P.paper({ w: 900, h: 1100 });

// ... 先淡彩（wash）→ 钢笔主轮廓（penPath / penEllipse）→ 暗部排线（hatch）→ 撒点（speckle）→ 右侧竖排署名（verticalText）...
return img;
```

运行时环境说明：
- 画布引擎 `P`（即 `window.Penwash`）已就绪，随机种子会按 `// seed: <数字>` 自动初始化（默认 `5`）。
- 也可以省略 `return img;`（只要调用了 `P.paper(...)` 或直接操作注入的 `img` 画布即可）。
- **严禁**在代码里出现连续三个反引号，也不要写外部网络请求或 `localStorage`。

---

## 二、引擎 API 速查（`P`）

| 方法 | 说明与手感 |
| :--- | :--- |
| `P.setSize(w, h)` / `P.paper({ w, h, color, grain: 9, fibers: 900, vintage: false })` | 米色纸（`P.PAPER = [243,236,221]`）+ 纸浆短纤维；默认干净米色纸，旧纸用 `vintage: true`（`P.PAPER_VINTAGE`）。 |
| `P.penPath(img, pts, opt)` | **钢笔线**：沿路径分小段抖动，线宽随手压起伏，偶尔断墨。主轮廓：`ink: P.INK, width: [1.0,2.0], alpha: [185,245], wobble: 1.0, gaps: 0.04, overdraw: 1`；辅助线：`ink: P.INK_SOFT, width: [0.7,1.3], alpha: [110,180]`；折线/直线传 `smooth: false`（可配 `overshoot: 3` 角上出头，`nib: true` 起笔加重）。 |
| `P.penEllipse(img, cx, cy, rx, ry, opt)` / `P.penArc(img, cx, cy, rx, ry, startDeg, endDeg, opt)` | 钢笔椭圆 / 弧线。杯口、碗沿记得传 `rough: 0.03–0.05` 别画得太圆。 |
| `P.hatch(img, mask, opt)` | **暗部排线**：`angle`（`90` 竖线、`0` 横线、`-35` 斜线）、`spacing: 4–6`、`ink: P.INK_SOFT`、`width: [0.6,1.2]`、`alpha: [90,170]`、`density: 0.85`、`cross: false`（暗部可开交叉排线）。 |
| `P.wash(img, polygon, [r,g,b], opt)` | **水彩淡彩**：`alpha: [65,115]`、`offset: [3,2]`（故意不贴线稿）、`feather: 2.5`、`layers: 2`、`edge: 0.35`（边缘颜料沉淀）、`texture: 0.45`（低频水痕；画实心留白或眼睛时传 `texture: 0`）。 |
| `P.washMask(img, mask, [r,g,b], opt)` | 直接给已有 `polyMask` 上淡彩。 |
| `P.speckle(img, polygon, [r,g,b], { n: 60, r: [0.6,1.6], alpha: [60,140] })` | 色块或杯垫周围撒一圈小点。 |
| `P.polyMask(polygon, { feather, grow, shrink })` | 多边形蒙版（供 `hatch` / `washMask` 用）。 |
| `P.catmull(pts, per=16, closed=false)` / `P.ellipsePts(cx, cy, rx, ry, opt)` / `P.blob(cx, cy, rx, ry, k=14, rough=0.14)` | 几何曲线与不规则闭合形。 |
| `P.verticalText(img, text, [x,y], { size: 26, ink: P.INK, alpha: 200, gap: 4, rot: 3 })` | 右侧竖排小字署名（一行主题 + 一行日期）。 |
| `P.penText(img, text, [x,y], { size: 22, ink: P.INK, alpha: 190, rot: 2 })` | 角落横排小字或字母落款。 |

---

## 三、风格标尺与避坑清单

1. **线在说话，色不说话**：钢笔线要肯落笔（主轮廓 `overdraw: 1`），色块少而薄、降饱和三成，大片留白是这个风格的一半——画区只占纸的六成左右。
2. **没有背景**：物件直接落在米色纸上，最多一条断断续续的轻桌面线；不要画背景墙、满屏天空或大面积满涂。
3. **淡彩故意偏一点**：`wash` 的 `offset: [4, 3]` 或 `[-3, 4]` 让水彩微微跑出钢笔线，才有手工淡彩的松弛感。
4. **控制排线区域**：`hatch` 只铺在暗部/阴影小区域（`spacing ≥ 4`），不要整张纸大面积排线。
5. **两点直线记得 `smooth: false`**：`penPath` 只有 2 个点或画有棱角的物体时传 `smooth: false`。
6. **默认颜色常量**：深褐钢笔墨 `P.INK = [58,44,36]`、柔墨 `P.INK_SOFT = [96,78,66]`；不透明物体遮盖底下线条时可先用 `P.wash(img, poly, P.PAPER, { alpha: [225,245], feather: 1.5, texture: 0, edge: 0 })` 盖底。
7. **右侧竖排署名**：在画面右侧空白处用 `P.verticalText` 竖写一行主题和日期，不要压到主体物件。
