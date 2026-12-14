let timer = 0;
function stopReplay() {
  clearInterval(timer);
  timer = 0;
  $('play').innerText = '播放曲线';
}
$('play').onclick = () => {
  if (timer) return stopReplay();
  if (+range.value === +range.max) at(1);
  const start = +range.value, t = performance.now();
  $('play').innerText = '暂停';
  timer = setInterval(() => {
    at(start + Math.floor((performance.now() - t) / 50));
    if (+range.value === +range.max) stopReplay();
  }, 50);
};
range.addEventListener('input', stopReplay);
chart.addEventListener('pointerdown', stopReplay);
$('pins').addEventListener('click', stopReplay);
function selectScene() {
  const i = Math.max(0, shots.findIndex(s => s.key === location.hash.slice(1)));
  load(i);
  at(1);
}
[...$('choices').children].forEach((b,i) => {
  b.onclick = () => {
    if (location.hash === '#'+shots[i].key) selectScene();
    else location.hash = shots[i].key;
  };
});
window.addEventListener('hashchange', selectScene);
selectScene();
