# 水彩手帐页绘制指南（journal-page）

一支在 `1080×1440` 水彩纸画布上作画的笔：几张水彩贴纸（淡水彩洇开 + 波浪裁切线）有大有小、歪着放、互相压着，标题压在纸胶带上，搭配宽和纸胶带、票根、横线/方格/牛皮纸卡片、一段草草的手写字、带虚线箭头的批注与零碎小涂鸦。

> 画给阿狸的手帐页，不是整齐罗列一排小图标，而是一整页有呼吸感的拼贴：有主角、有挤成一堆的小物、有故意空着的留白。

---

## 一、输出格式（必须严格遵守）

使用独立代码块包裹，语言标识固定写 `journal-page`：

```journal-page
// title: 手帐页标题
// seed: 5
// 主角：...；留白：...；胶带：...

const kit = WJ.kit(J, WC);
const { R, ctx, at, tf, fillP, fillAll, paint, wet, pen, cut, later } = kit;
// ... 水彩层（贴纸、底）...
kit.finish(0.13);
// ... 干了以后：胶带、标题、卡片、正文、批注、涂鸦 ...

// 可选：返回落款对象（不需要落款可省略或 return null）
return { name: '你的名字', tail: ' · 10.11', x: 790, y: 96, size: 44, color: '#3a2f31', rot: -0.03 };
```

运行时环境已经自动完成：
- 画布初始化（`1080×1440`）、随机种子（默认 `5`，可用 `// seed: <数字>` 指定）、水彩纸底纹（`WC.paper(...)`）以及手写字体加载（`Sunrise`、`Homemade`、`Cedarville`、中文回退 `"HanziPen SC"`）。
- 代码体会在 `async (J, WC) => { ... }` 环境中执行，`J`、`WC`、`WJ`、`JP`、`Sig` 均已就绪。
- **严禁**在代码内部出现连续三个反引号（避免提前截断代码块），也不要写外部网络请求或 `localStorage`。

---

## 二、一页上能放什么（菜单，不是清单）

没有固定数量，这页需要什么就放什么，疏密看留白。**水彩贴纸每页都要有**，其余材料挑几种即可，**别照单全配**——全配齐会像模板。

- **水彩贴纸**：每样东西是一小块淡水彩，里面几层颜色自己洇开，亮处留白，外面一圈断断续续的波浪裁切线。物件本身不画表情脸。
- **直接画在纸上的底**（可选）：野餐毯、一片天、一块桌布——不加裁切边，可出血出页面，贴纸散在上面。
- **标题**：大号手写英文或中英混排压在纸胶带上，下面一行小字和手画线（`JP.title`）。
- **宽和纸胶带**：印小图案（云、雨滴、银杏、星星……），两头撕毛边、半透明（`J.washi` + `JP.washiRow`）。可横贯整页，也可斜着压住一角。
- **窄纸胶带**：贴卡片角，条纹/波点/格子/雪花/循环印字（`J.tape`）。
- **票根**：撕票口、虚线、条码、挂绳（`JP.ticket`，在 `kit.finish()` 之前调用），可塞在卡片底下只露一半。
- **卡片**：横线 / 方格 / 点阵 / 牛皮纸 / 白纸，写待办、清单或给阿狸的几句话（`JP.card`）。
- **正文**：一段英文连笔手写体 Homemade Apple（`JP.para`），或配一句中文小字。
- **批注**：一句小字 + 弯弯的虚线箭头指向某样东西，落在画过的地方就垫一张小纸签（`JP.note`）。
- **涂鸦**：雨滴、云、雪花、星星、闪光、飘落虚线轨迹。

---

## 三、动笔前先定三件事（写在开头注释里）

1. **主角**是哪样、放哪个角、多大（比如右上大伞、右下出血格子毯）。
2. **白留在哪**：留出一整块呼吸感，不要把 1080×1440 均匀塞满。
3. **胶带走哪个方向**：横贯、竖贯、斜贴一角、或只贴一截。

排版小诀窍：
- **每样都歪一点**：`const put = (x, y, s = 1, rot = 0) => pts => tf(pts, { x, y, s, rot });`，旋转 `-0.15` 到 `0.15` 弧度，大小 `0.85` 到 `1.5` 错落有致。
- **互相压着**：卡片压票根、胶带压卡片角、批注箭头跨过空白指过去。
- **层次铁律**：水彩（贴纸、底、票根）全在 `kit.finish(0.13)` 之前画；`kit.finish()` 之后再画胶带 → 标题 → 卡片 → 正文 → 批注 → 涂鸦。两张水彩叠在一起时，后面那张用 `reserve` 留出前面那张的位置。

---

## 四、工具箱速查

### `kit = WJ.kit(J, WC)`
| 方法 | 说明 |
| :--- | :--- |
| `tf(pts, { x, y, s, rot })` | 局部坐标 → 画布坐标（常包成 `put`） |
| `fillP(pts)` / `fillAll([pts...])` | 蒙版填充函数（供 `reserve`、`layer.draw` 使用） |
| `strokePoly(pts, hw)` | 粗线（伞杆、杯把、提手）→ 闭合外形，供 `paint` / `cut`；`hw` 可为常数或 `p => 半宽` |
| `paint(pts, layers, opt)` | 湿画一块。`layer`: `{ color: [r,g,b], density, draw?, blur?, grad? }`；`opt`: `{ reserve?, edge? }` |
| `wet(draw, layers, opt)` | 同上，外形用自定义 `draw(ctx)`（如 evenodd 挖洞杯把） |
| `pen(pts, opt)` / `cut(pts, opt)` / `later(fn)` | 水彩干后再画的钢笔细线 / 波浪裁切线（`opt.exclude` 排除相邻部件） / 自定义回调 |
| `finish(relief)` | 水彩落纸打光（通常 `0.13`），再统一绘制 `later` / `pen` / `cut` |

### `JP`（手帐材料）
- **在 `kit.finish()` 之前**：
  - `JP.ticket(J, kit, { x, y, rot, w, h, title, titleSize, titleFont, font, lines, number, stub, paper, ink, string, barcode, exclude })`：票根，返回外形点列。
- **在 `kit.finish()` 之后**：
  - `JP.title(J, text, x, y, { size, font, rot, sub, subFont, color, tape, tapeLen, tapeColor, tapeKind, tapeRot, underline, lineColor })`：压胶带的标题 + 副标题 + 手画线。
  - `JP.card(J, { x, y, w, h, rot, paper, color, title, titleFont, titleInk, todos, lines, font, ink, lineHeight, top, lineColor, tape, tapeColor, tapeKind })`：卡片（`paper`: `'lined'|'grid'|'dot'|'kraft'|'plain'`；`tape`: `'diagonal'|'top'|'none'`；`todos`: `[['事项', true/false], ...]`）。
  - `JP.note(J, text, x, y, [tx, ty] | null, { from, bend, font, color, rot, bg })`：批注 + 虚线箭头（目标传 `null` 则只写字；`bg: true` 垫小纸签）。
  - `JP.para(J, text, x, y, maxW, { font, cjk, color, lineHeight, rot })`：自动折行正文，默认 `22px Homemade`。
  - `JP.washiRow(tc, len, wid, [motif...], { start, step, scale, dots, dotColor })`：配合 `J.washi` 的 `pattern` 回调沿胶带排布小图案。
  - `J.washi(x, y, len, wid, rot, { color, pattern, alpha, cover })` / `J.tape(x, y, len, wid, rot, { color, kind, alpha })`：宽和纸胶带 / 窄纸胶带（`kind`: `'stripes'|'dots'|'grid'|'snow'|'text'`）。
  - 小涂鸦：`JP.flake(J, x, y, s)`、`JP.drop(J, x, y, s)`、`JP.cloud(J, x, y, s)`、`J.star(ctx, x, y, r, opt)`、`J.sparkle(ctx, x, y, r, opt)`、`J.heart(ctx, x, y, r, opt)`。

### `J` 基础几何与文字
`J.text(ctx, str, x, y, { font, color, rot, spacing })`、`J.line`、`J.curl(x, y, s, rot)`、`J.catmull(pts, closed, step)`、`J.ellipse(cx, cy, rx, ry, rot, n, mod)`、`J.arc(cx, cy, rx, ry, a0, a1, n)`、`J.dot(ctx, x, y, r, color)`。

---

## 五、手感与避坑清单

1. **淡雅通透**：单个贴纸 `density` 控制在 `0.35–0.65`，亮处用 `reserve` 留白，不要涂白颜料；大面积底色（毯子、天空）每层 `density ≤ 0.25`。
2. **柔和阴影**：影子做成同一物件里的一层 `{ draw: fillP(...), blur: 12–18, color, density: 0.3–0.42 }`，让颜色自然洇进去。
3. **白色物件**：奶油、书页、雪球底色 `density 0.08–0.30`，靠冷灰阴影和波浪裁切线立住。
4. **多零件防穿线**：多个零件拼成的物件，`cut` 时务必用 `{ exclude: [相邻零件] }` 避免裁切线横穿内部；小于 25px 的小物件不画裁切线。
5. **`kit.finish()` 覆盖画布**：`finish()` 之前直接画在 `ctx` 上的内容会被水彩层覆盖，胶带/文字/卡片一律放在 `finish()` 之后（或登记到 `later`）。
6. **`J.catmull` 防打结**：长直线与短弧直接相接时不要整段丢进 `catmull`，直线段可均匀插点后拼接。
7. **数字与字体**：数字、日期优先用 `Sunrise`（如 `'36px Sunrise, "HanziPen SC"'`，中文自动回退）；英文正文用 `'22px Homemade'`（宽 340–460，行高 41）。
8. **落款**：写在代码末尾 `return { name: '你的名字', tail: ' · 10.11', x: 790, y: 96, size: 44, color: '#3a2f31', rot: -0.03 };`，放在标题对角或留白角落，别压在主角上。
