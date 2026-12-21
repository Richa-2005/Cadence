const film = document.querySelector('video');
film.addEventListener('error', () => {
  film.hidden = true;
  document.querySelector('#demo [role=status]').hidden = false;
});
const cover = document.querySelector('.cover');
cover.addEventListener('click', () => {
  cover.hidden = true;
  film.hidden = false;
  film.src = 'cadence-demo.mp4';
  film.focus();
  // Keep the native controls available if automatic playback is blocked.
  film.play().catch(() => {});
}, {once:true});
