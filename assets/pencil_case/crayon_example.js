// title: 傍晚拐角的小屋与暖灯
// seed: 7

C.setSize(880, 1250);
let img = C.createCanvas(880, 1250, C.PAPER);

// 1. 傍晚天空（留出四周画纸白边）
const skyMask = C.softMask(C.quad(110, 190, 770, 560, 12, 0), { feather: 8, grow: 3 });
img = C.crayon(img, skyMask, [174, 198, 232], { direction: 5, spread: 14, n: 1800, length: [28, 60], alpha: [85, 145] });
img = C.crayon(img, C.softMask(C.quad(115, 420, 765, 575, 10, 0), { feather: 10, grow: 2 }), [246, 196, 168], { direction: 2, spread: 16, n: 900, length: [24, 52], alpha: [75, 130] });

// 2. 地面小路
const roadMask = C.softMask(C.quad(110, 555, 770, 910, 10, 0), { feather: 7, grow: 3 });
img = C.crayon(img, roadMask, [232, 220, 198], { direction: -4, spread: 15, n: 1500, length: [24, 54], alpha: [95, 160] });
img = C.scribble(img, roadMask, [196, 180, 154], { n: 12, length: [35, 75], direction: -12, alpha: [35, 75] });

// 3. 歪歪的小房子（杏粉墙 + 奶蓝屋顶）
const wallPoly = C.quad(270, 445, 590, 790, 7, -0.025);
const wallMask = C.softMask(wallPoly, { feather: 5, grow: 3 });
img = C.crayon(img, wallMask, [244, 190, 166], { direction: 88, spread: 14, n: 1700, length: [20, 44], alpha: [115, 190] });
img = C.scribble(img, wallMask, [218, 152, 128], { n: 10, length: [24, 52], direction: -32, alpha: [35, 75] });
img = C.crayonLine(img, [...wallPoly, wallPoly[0]], [156, 104, 88], { width: [1.1, 1.9], alpha: [130, 200] });

const roofPoly = [[242, 460], [430, 326], [616, 452]];
const roofMask = C.softMask(roofPoly, { feather: 4, grow: 3 });
img = C.crayon(img, roofMask, [142, 168, 206], { direction: -18, spread: 16, n: 1100, length: [18, 40], alpha: [120, 200] });
img = C.crayonLine(img, [...roofPoly, roofPoly[0]], [88, 108, 146], { width: [1.2, 2.0], alpha: [140, 210] });

// 4. 亮着的暖黄小窗 + 光晕
const haloMask = C.softMask(C.blob(430, 565, 86, 78, 14, 0.16), { feather: 12, grow: 0 });
img = C.crayon(img, haloMask, [255, 224, 124], { direction: 0, spread: 40, n: 320, length: [14, 28], alpha: [22, 48] });
const winPoly = C.quad(378, 518, 482, 612, 4, 0.01);
img = C.crayon(img, C.softMask(winPoly, { feather: 2, grow: 1 }), [255, 214, 96], { direction: 80, spread: 20, n: 450, length: [12, 26], alpha: [175, 235] });
img = C.crayonLine(img, [...winPoly, winPoly[0]], [124, 88, 66], { width: [1.1, 1.8], alpha: [150, 220] });
img = C.crayonLine(img, [[430, 518], [430, 612]], [124, 88, 66], { width: [1.0, 1.6], alpha: [140, 210] });
img = C.crayonLine(img, [[378, 565], [482, 565]], [124, 88, 66], { width: [1.0, 1.6], alpha: [140, 210] });

// 5. 笑脸白云（一点活气）
const cloudPts = C.blob(626, 286, 62, 34, 14, 0.22);
img = C.crayon(img, C.softMask(cloudPts, { feather: 4, grow: 2 }), [250, 248, 242], { direction: 0, spread: 25, n: 420, length: [14, 28], alpha: [155, 225] });
img = C.crayonLine(img, [[610, 282], [612, 284]], [92, 82, 76], { width: [1.6, 2.2], alpha: [190, 240] });
img = C.crayonLine(img, [[640, 282], [642, 284]], [92, 82, 76], { width: [1.6, 2.2], alpha: [190, 240] });
img = C.crayonLine(img, C.catmull([[614, 294], [626, 302], [638, 294]], 10), [92, 82, 76], { width: [0.9, 1.4], alpha: [160, 220] });

// 6. 纸纹（画完色块、写字前）
img = C.paperGrain(img, 0.09);

// 7. 顶部英文小标题 + 弯指线注记 + 底部手写一句话
img = C.wobblyText(img, "Evening Window", [122, 108], C.fontLatin(44), [78, 64, 58], { rot: 8, bounce: 4, solidAlpha: 0.85, density: 0.28 });
img = C.squiggle(img, [238, 610], [372, 574], [110, 88, 76], { bend: 18, ring: 6 });
img = C.wobblyText(img, "留着灯等你", [112, 616], C.fontCjk(30), [98, 76, 66], { rot: 6, bounce: 3, solidAlpha: 0.95, density: 0.16 });

const note = "天黑前，先把暖灯给你点上";
const noteFont = C.fontCjk(44);
const nw = C.wobblyTextWidth(note, noteFont);
img = C.wobblyText(img, note, [(880 - nw) / 2, 1018], noteFont, [68, 54, 48], { rot: 5, bounce: 3, solidAlpha: 0.94, density: 0.16 });
img = C.wobblyText(img, "阿澈 · 12.23", [640, 1138], C.fontCjk(28), [128, 110, 98], { rot: 4, bounce: 2, solidAlpha: 0.92, density: 0.15 });

return img;
