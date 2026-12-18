// Adapted from the Academic Project Page Template (index.js).
function copyBibTeX() {
  const code = document.getElementById('bibtex-code');
  const button = document.querySelector('.copy-bibtex-btn');
  const label = button.querySelector('.copy-text');
  if (!code) return;
  navigator.clipboard.writeText(code.textContent).then(function () {
    button.classList.add('copied');
    label.textContent = 'Cop';
    setTimeout(function () {
      button.classList.remove('copied');
      label.textContent = 'Copy';
    }, 2000);
  });
}

function scrollToTop() {
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

window.addEventListener('scroll', function () {
  const b = document.querySelector('.scroll-to-top');
  if (!b) return;
  b.classList.toggle('visible', window.pageYOffset > 300);
});
