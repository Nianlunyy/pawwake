// title: Rainy Sunday
// seed: 5
// 主角：右上角大号灰蓝雨伞；留白：中右与标题下方；胶带：宽和纸胶带微斜横贯中段

const kit = WJ.kit(J, WC);
const { R, ctx, tf, fillP, fillAll, paint, wet, pen, cut, later } = kit;
const SLATE = [126, 148, 182], STORM = [86, 102, 140], MUSTARD = [232, 190, 100];
const ROSE = [224, 166, 160], CREAM = [242, 234, 218], RAIN = [168, 192, 216];
const shade = (T, x, y, rx, ry, blur = 14, color = [118, 132, 168], density = 0.4) => ({
  draw: fillP(T(J.ellipse(x, y, rx, ry))), blur, color, density,
});
const put = (x, y, s = 1, rot = 0) => pts => tf(pts, { x, y, s, rot });

// 1. 主角：还在滴水的灰蓝雨伞（右上）
{
  const T = put(800, 330, 1.4, 0.14);
  const tips = [-112, -68, -23, 23, 68, 112];
  const rib = x => Array.from({ length: 17 }, (_, i) => {
    const t = i / 16 * Math.PI / 2;
    return [x * Math.sin(t), -6 - 92 * Math.cos(t)];
  });
  const scallop = (xa, xb) => J.arc((xa + xb) / 2, -6, (xb - xa) / 2, 10, 0, -Math.PI, 12);
  const bottom = [];
  for (let k = tips.length - 1; k >= 1; k--) bottom.push(...scallop(tips[k - 1], tips[k]).slice(1));
  const left = rib(-112).reverse(), right = rib(112).slice(1), under = bottom.slice(0, -1);
  const canopy = T([...left, ...right, ...under]);
  const panel = k => T([...rib(tips[k]), ...scallop(tips[k], tips[k + 1]).reverse().slice(1, -1), ...rib(tips[k + 1]).reverse()]);
  const line = (y0, y1) => Array.from({ length: Math.ceil((y1 - y0) / 2) + 1 }, (_, i) => [0, Math.min(y1, y0 + i * 2)]);
  const bend = [...J.arc(-17, 92, 17, 17, 0, Math.PI, 24).slice(1), [-34, 88], [-34, 84]];
  const shaft = T(kit.strokePoly(line(-20, 66), 2.4));
  const handle = T(kit.strokePoly([...line(60, 92), ...bend], 6.2));
  const stick = T(kit.strokePoly([...line(-20, 92), ...bend], p => (p[1] < 60 ? 2.4 : 6.2)));

  paint(shaft, [{ color: [140, 142, 152], density: 0.55 }], { reserve: fillAll([canopy, handle]), edge: 0.4 });
  paint(handle, [{ color: [204, 150, 92], density: 0.6 }, shade(T, -14, 106, 16, 10, 4, [150, 98, 56], 0.4)], { edge: 0.5 });
  paint(canopy, [
    { color: SLATE, density: 0.5 },
    { draw: fillAll([panel(1), panel(3)]), blur: 2, color: STORM, density: 0.28 },
    shade(T, 64, -26, 54, 48, 16, [70, 86, 130], 0.32),
  ], { reserve: fillP(T(J.ellipse(-58, -60, 6, 24, 0.62))) });
  for (const x of [-68, -23, 23, 68]) pen(T(rib(x)), { ink: 'rgba(60,70,104,0.32)', lw: 1.2 });
  later(() => tips.forEach(x => J.dot(ctx, ...T([[x, -6]])[0], 2.4, 'rgba(60,64,80,0.85)')));
  cut(canopy);
  cut(stick, { exclude: [canopy], lw: 3, dmin: 8, dmax: 22 });
}

// 2. 伯爵茶马克杯（中右下方）
{
  const T = put(856, 920, 1.05, 0.1);
  const body = T([
    ...J.catmull([[-56, -58], [-55, 0], [-52, 54], [-40, 70], [40, 70], [52, 54], [55, 0], [56, -58]], false, 3),
    ...J.arc(0, -58, 56, 14, 0, -Math.PI, 30).slice(1, -1),
  ]);
  const opening = T(J.ellipse(0, -58, 52, 11.5, 0, 56));
  const tea = T(J.ellipse(0, -55.5, 47, 8.5, 0, 56));
  const handleO = T(J.ellipse(72, 2, 26, 32)), handleI = T(J.ellipse(72, 2, 14, 20));
  const tag = T(tf([[-11, -13], [11, -13], [11, 13], [-11, 13]], { x: -76, y: 26, rot: 0.12 }));

  wet(c => { J.path(c, handleO); J.path(c, handleI); c.fill('evenodd'); },
    [{ color: CREAM, density: 0.32 }, shade(T, 84, 14, 20, 26, 6, [150, 160, 186], 0.4)], { reserve: fillP(body) });
  paint(body, [
    { color: CREAM, density: 0.3 },
    shade(T, 44, 20, 34, 56, 14, [150, 160, 186], 0.42),
  ], { reserve: c => { fillP(T(J.ellipse(-38, 4, 6, 30, 0.04)))(c); fillP(opening)(c); } });
  paint(opening, [{ color: [226, 220, 210], density: 0.3 }], { reserve: fillP(tea), edge: 0.4 });
  paint(tea, [{ color: [184, 120, 64], density: 0.62 }], { reserve: fillP(T(J.ellipse(-24, -57, 9, 2, -0.05))) });
  paint(tag, [{ color: MUSTARD, density: 0.55 }], { edge: 0.6 });
  pen(T([[-18, -56], [-48, -68], [-64, -30], [-76, 13]]), { smooth: true, ink: 'rgba(110,96,84,0.65)', lw: 1.2 });
  for (const x0 of [-18, 4, 26]) pen(T([[x0, -78], [x0 - 6, -94], [x0 + 4, -110], [x0 - 3, -126]]), { smooth: true, ink: 'rgba(150,140,140,0.55)', lw: 1.8 });
  cut(body);
  cut(handleO, { exclude: [body], lw: 3.6 });
  cut(handleI, { exclude: [body], lw: 2.6, dmin: 8, dmax: 20 });
  cut(tag, { lw: 2.6, dmin: 6, dmax: 14 });
}

// 3. 豆沙粉书签小本子（中左）
{
  const T = put(300, 490, 1.08, -0.08);
  const cover = T(J.catmull([[-118, -56], [0, -64], [118, -56], [122, 62], [0, 70], [-122, 62]], true, 3));
  const pages = T(J.catmull([[-108, -48], [0, -54], [108, -48], [110, 52], [0, 58], [-110, 52]], true, 3));
  const ribbon = T([[-4, -46], [4, -46], [5, 62], [10, 102], [2, 95], [-4, 104], [-4, 62]]);
  paint(cover, [{ color: SLATE, density: 0.58 }, shade(T, 55, 50, 70, 22, 12, STORM, 0.3)], { reserve: fillAll([pages, ribbon]) });
  paint(pages, [{ color: CREAM, density: 0.2 }, shade(T, 0, 6, 16, 54, 10, [168, 158, 158], 0.34)]);
  paint(ribbon, [{ color: ROSE, density: 0.6 }], { edge: 0.5 });
  pen(T([[0, -52], [0, 56]]), { ink: 'rgba(110,90,80,0.4)', lw: 1.2 });
  cut(cover);
  cut(ribbon, { exclude: [cover], lw: 2.6, dmin: 6, dmax: 14 });
}

kit.finish(0.13);

// ════ 干了以后：胶带、标题、卡片、正文、批注、涂鸦 ════
const rainPattern = (tc, len, wid) => {
  const cy = wid / 2;
  for (let x = 8; x < len; x += 14) {
    for (const yy of [7, wid - 7]) {
      tc.fillStyle = 'rgba(232,190,100,0.8)';
      tc.beginPath(); tc.arc(x + (yy > cy ? 7 : 0), yy, 1.8, 0, 7); tc.fill();
    }
  }
  let i = 0;
  for (let x = 44; x < len - 30; x += 76) {
    tc.save(); tc.translate(x, cy + R(-2, 2)); tc.rotate(R(-0.08, 0.08)); tc.scale(1.35, 1.35);
    if (i++ % 2 === 0) {
      tc.fillStyle = '#fbfbfd';
      for (const [cx, cyy, r] of [[-9, 2, 7], [0, -3, 9], [9, 2, 7]]) { tc.beginPath(); tc.arc(cx, cyy, r, 0, 7); tc.fill(); }
      tc.fillRect(-16, 2, 32, 7);
    } else {
      tc.fillStyle = '#8fa6cc';
      for (const [dx, dy] of [[-7, -5], [6, 3]]) {
        tc.beginPath(); tc.moveTo(dx, dy - 6); tc.quadraticCurveTo(dx + 4, dy + 1, dx, dy + 4);
        tc.quadraticCurveTo(dx - 4, dy + 1, dx, dy - 6); tc.fill();
      }
    }
    tc.restore();
  }
};
J.washi(540, 716, 1140, 88, 0.03, { color: '#d9deea', pattern: rainPattern });

JP.title(J, 'Rainy Sunday', 84, 158, { sub: '下雨天，哪儿也不去', tapeColor: '#cfd9ea' });
JP.card(J, {
  x: 420, y: 940, w: 380, h: 230, rot: -0.045,
  title: 'today, maybe',
  todos: [['泡一壶伯爵茶', true], ['把第四章看完', false], ['窝在被子里听雨', true]],
});
JP.para(J, "Rain all day. The tea went cold twice, and some Sundays are just for staying in together.", 340, 1152, 360);

JP.note(J, 'still dripping', 555, 550, [668, 495], { font: '30px Sunrise', bend: 14, from: [638, 535] });
JP.note(J, '快看完了', 415, 330, [388, 420], { bend: -12, from: [446, 342] });
JP.note(J, '热乎乎的', 920, 1080, [898, 1005], { bend: -10, from: [945, 1055] });

for (const [x, y, s] of [[560, 150, 1], [620, 210, 0.8], [1005, 560, 0.9], [72, 620, 1]]) JP.drop(J, x, y, s);
JP.cloud(J, 670, 112, 1.05);
J.sparkle(ctx, 1008, 820, 11, { fill: '#e8c48a' });

return { name: 'Pawwake', tail: ' · 10.11', x: 785, y: 96, size: 44, color: '#3a2f31', rot: -0.03 };
