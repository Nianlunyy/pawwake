// title: 午后热茶与半颗柠檬
// seed: 11

P.setSize(900, 1100);
let img = P.paper({ w: 900, h: 1100 });

// 桌面一条断断续续的轻线
img = P.penPath(img, [[150, 738], [320, 734], [520, 739], [685, 735]], {
  ink: P.INK_SOFT, width: [0.6, 1.1], alpha: [95, 145], wobble: 1.4, gaps: 0.14, smooth: true,
});

// 1. 马克杯（先上偏移水彩淡彩，再落钢笔线与暗部排线）
const cx = 365, cy = 540;
const cupBody = [
  [cx - 88, cy - 82], [cx + 88, cy - 82],
  [cx + 80, cy + 128], [cx + 58, cy + 148],
  [cx - 58, cy + 148], [cx - 80, cy + 128],
];
// 杯底投影淡彩
img = P.wash(img, P.blob(cx + 28, cy + 154, 108, 22, 16, 0.12), [148, 134, 118], {
  alpha: [48, 76], offset: [2, 2], feather: 4, layers: 1, edge: 0.2, texture: 0.4,
});
// 釉面淡青色（故意偏出线稿一点）
img = P.wash(img, cupBody, [154, 184, 178], {
  alpha: [68, 106], offset: [5, 4], feather: 2.5, layers: 2, edge: 0.38, texture: 0.48,
});
// 茶汤暖琥珀色
const teaRim = P.ellipsePts(cx, cy - 80, 78, 21, { n: 36, rough: 0.03 });
img = P.wash(img, teaRim, [196, 134, 68], {
  alpha: [95, 135], offset: [2, 1], feather: 1.8, layers: 2, edge: 0.35, texture: 0.35,
});

// 杯身右侧暗部竖排线
const shadePoly = [[cx + 24, cy - 60], [cx + 84, cy - 62], [cx + 76, cy + 132], [cx + 18, cy + 140]];
img = P.hatch(img, P.polyMask(shadePoly), {
  angle: 88, spacing: 5.2, ink: P.INK_SOFT, width: [0.6, 1.1], alpha: [85, 145], density: 0.88,
});

// 钢笔主轮廓（抖动 + 轻微复描）
img = P.penEllipse(img, cx, cy - 82, 88, 25, { rough: 0.035, width: [1.0, 1.9], alpha: [185, 240], wobble: 1.0, overdraw: 1 });
img = P.penPath(img, [[cx - 88, cy - 80], [cx - 82, cy + 126], [cx - 56, cy + 148], [cx + 56, cy + 148], [cx + 82, cy + 126], [cx + 88, cy - 80]], {
  width: [1.0, 2.0], alpha: [185, 245], wobble: 1.1, gaps: 0.04, smooth: true, overdraw: 1, nib: true,
});
// 杯把
const handlePts = [[cx + 84, cy - 36], [cx + 136, cy - 28], [cx + 142, cy + 36], [cx + 124, cy + 84], [cx + 80, cy + 88]];
img = P.penPath(img, handlePts, { width: [1.1, 2.0], alpha: [185, 240], wobble: 1.1, overdraw: 1 });
// 两缕轻飘热气
img = P.penPath(img, [[cx - 22, cy - 118], [cx - 34, cy - 168], [cx - 12, cy - 216], [cx - 26, cy - 260]], {
  ink: P.INK_SOFT, width: [0.6, 1.2], alpha: [95, 155], wobble: 1.5, gaps: 0.1,
});
img = P.penPath(img, [[cx + 18, cy - 124], [cx + 32, cy - 172], [cx + 10, cy - 218]], {
  ink: P.INK_SOFT, width: [0.6, 1.1], alpha: [85, 145], wobble: 1.5, gaps: 0.12,
});

// 2. 旁边的半颗柠檬（小配角）
const lx = 574, ly = 676;
const lemonOuter = P.ellipsePts(lx, ly, 58, 38, { n: 32, rough: 0.05, rot: -0.22 });
img = P.wash(img, lemonOuter, [238, 206, 86], {
  alpha: [85, 128], offset: [4, -2], feather: 2.0, layers: 2, edge: 0.4, texture: 0.4,
});
img = P.penEllipse(img, lx, ly, 58, 38, { rough: 0.05, rot: -0.22, width: [0.9, 1.7], alpha: [180, 235], wobble: 0.9, overdraw: 1 });
img = P.penEllipse(img, lx, ly, 44, 27, { rough: 0.04, rot: -0.22, ink: P.INK_SOFT, width: [0.6, 1.1], alpha: [120, 175], wobble: 0.7 });
// 柠檬瓣辐射线
for (let i = 0; i < 6; i++) {
  const a = (i * Math.PI) / 3 - 0.22;
  img = P.penPath(img, [[lx, ly], [lx + Math.cos(a) * 40, ly + Math.sin(a) * 24]], {
    ink: P.INK_SOFT, width: [0.6, 1.0], alpha: [110, 165], wobble: 0.6, smooth: false,
  });
}
// 桌面轻撒点
img = P.speckle(img, P.blob(460, 720, 180, 36, 14, 0.15), P.INK_SOFT, { n: 45, r: [0.6, 1.4], alpha: [55, 115] });

// 3. 右侧竖排署名与日期
img = P.verticalText(img, "午后热茶与半颗柠檬", [756, 230], { size: 28, ink: P.INK, alpha: 205, gap: 6, rot: 2.5 });
img = P.verticalText(img, "十二月廿三", [716, 300], { size: 22, ink: P.INK_SOFT, alpha: 175, gap: 5, rot: 2 });
img = P.penText(img, "A.", [748, 860], { size: 24, ink: P.INK_SOFT, alpha: 170, rot: 3 });

return img;
