/* 来源链接的公共判断：演示占位地址不给可点链接。 */
(function () {
  'use strict';
  const DEMO_DOMAINS = ['example.com', 'example.org', 'example.net', 'example.invalid'];
  const HTTP = /^https?:\/\//i;
  function hostOf(url) {
    try { return new URL(String(url || '').trim(), location.origin).hostname.toLowerCase(); }
    catch (err) { return ''; }
  }
  function isDemo(url) {
    const host = hostOf(url);
    return !!host && DEMO_DOMAINS.some((domain) => host === domain || host.endsWith('.' + domain));
  }
  function href(url) {
    const text = String(url || '').trim();
    if (!HTTP.test(text) || isDemo(text)) return '';
    return text;
  }
  window.LinkUtil = { href, isDemo, hostOf };
})();
