/* Browser-suite reports work on static hosting and the optional local server. */
(function (root) {
  'use strict';
  const local = ['http:', 'https:'].includes(location.protocol)
    && /^(localhost|127(?:\.\d{1,3}){3}|\[::1\])$/.test(location.hostname);
  let saveFailure = null;
  let downloadUrl;

  function panel() {
    let element = document.getElementById('browser-report');
    if (!element) {
      element = document.createElement('section');
      element.id = 'browser-report';
      const message = document.createElement('p');
      message.id = 'browser-report-message';
      message.setAttribute('role', 'status');
      const link = document.createElement('a');
      link.id = 'browser-report-download';
      link.textContent = 'Download report JSON';
      link.hidden = true;
      element.append(message, link);
      document.body.append(element);
    }
    return element;
  }

  async function post(path, report) {
    if (!local || saveFailure) return false;
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 5000);
    try {
      const response = await fetch(path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(report),
        signal: controller.signal,
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return true;
    } catch (error) {
      saveFailure = error.name === 'AbortError' ? 'the local server did not respond' : error.message;
      panel();
      document.getElementById('browser-report-message').textContent =
        `Could not save to the local server: ${saveFailure}. The completed report will still be available to download.`;
      return false;
    } finally {
      clearTimeout(timeout);
    }
  }

  async function progress(report) {
    return post('/progress', report);
  }

  async function finish(report) {
    panel();
    if (downloadUrl) URL.revokeObjectURL(downloadUrl);
    downloadUrl = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2) + '\n'], { type: 'application/json' }));
    const link = document.getElementById('browser-report-download');
    const name = location.pathname.split('/').pop().replace(/\.html?$/i, '') || 'browser';
    link.href = downloadUrl;
    link.download = `${name.replace(/[^a-zA-Z0-9_-]/g, '-')}-report.json`;
    link.hidden = false;
    const message = document.getElementById('browser-report-message');
    message.textContent = local ? 'Saving to the local server… You can also download this report.'
      : 'Download this report to keep a copy. This static page does not save it to a server.';
    const saved = await post('/result', report);
    if (local) message.textContent = saved
      ? 'Report saved by the local server. You can also download a copy.'
      : `Could not save to the local server: ${saveFailure}. Download the report to keep a copy.`;
    return saved;
  }

  root.BrowserReports = { progress, finish };
})(globalThis);
