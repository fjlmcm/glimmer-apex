(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  } else {
    root.LoopyMarkdown = api;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  function escapeHtml(text) {
    return String(text ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function safeUrl(raw) {
    const trimmed = String(raw || '').trim();
    if (/^https?:\/\//i.test(trimmed) || trimmed.startsWith('/')) {
      return trimmed;
    }
    return null;
  }

  function renderInline(raw) {
    const codeSpans = [];
    let withPlaceholders = String(raw || '').replace(/`([^`\n]+)`/g, (_, code) => {
      const idx = codeSpans.length;
      codeSpans.push(`<code>${escapeHtml(code)}</code>`);
      return `\u0000CODE${idx}\u0000`;
    });

    let escaped = escapeHtml(withPlaceholders);

    escaped = escaped.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (full, label, href) => {
      const checked = safeUrl(href);
      if (!checked) return full;
      return `<a href="${escapeHtml(checked)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    });

    escaped = escaped.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
    escaped = escaped.replace(/(^|[^\*])\*([^*\n]+)\*(?!\*)/g, '$1<em>$2</em>');
    escaped = escaped.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codeSpans[Number(idx)] || '');
    return escaped;
  }

  function renderCodeBlock(lang, lines) {
    const cleanLang = escapeHtml((lang || 'text').trim() || 'text');
    const codeText = escapeHtml(lines.join('\n'));
    return (
      `<div class="code-block">` +
      `<div class="code-head"><span>${cleanLang}</span>` +
      `<button type="button" class="msg-action-btn copy-code-btn">Copy</button></div>` +
      `<pre><code>${codeText}</code></pre></div>`
    );
  }

  function renderMarkdown(markdown) {
    const src = String(markdown || '').replace(/\r\n?/g, '\n');
    if (!src.trim()) return '';

    const lines = src.split('\n');
    const out = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];

      const fenceMatch = line.match(/^```(.*)$/);
      if (fenceMatch) {
        const lang = fenceMatch[1];
        const codeLines = [];
        i += 1;
        while (i < lines.length && !lines[i].startsWith('```')) {
          codeLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length && lines[i].startsWith('```')) {
          i += 1;
        }
        out.push(renderCodeBlock(lang, codeLines));
        continue;
      }

      if (!line.trim()) {
        i += 1;
        continue;
      }

      const heading = line.match(/^(#{1,4})\s+(.*)$/);
      if (heading) {
        const lvl = heading[1].length;
        out.push(`<h${lvl}>${renderInline(heading[2])}</h${lvl}>`);
        i += 1;
        continue;
      }

      if (line.startsWith('>')) {
        const bqLines = [];
        while (i < lines.length && lines[i].startsWith('>')) {
          bqLines.push(lines[i].replace(/^>\s?/, ''));
          i += 1;
        }
        out.push(`<blockquote><p>${renderInline(bqLines.join(' '))}</p></blockquote>`);
        continue;
      }

      if (/^\|.+\|\s*$/.test(line) && i + 1 < lines.length && /^\|[\s:-]+\|/.test(lines[i + 1])) {
        const headerCells = line.split('|').slice(1, -1).map((c) => renderInline(c.trim()));
        i += 2;
        const rows = [];
        while (i < lines.length && /^\|.+\|\s*$/.test(lines[i])) {
          rows.push(lines[i].split('|').slice(1, -1).map((c) => renderInline(c.trim())));
          i += 1;
        }
        const thead = `<thead><tr>${headerCells.map((h) => `<th>${h}</th>`).join('')}</tr></thead>`;
        const tbody = `<tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody>`;
        out.push(`<table>${thead}${tbody}</table>`);
        continue;
      }

      if (/^\s*[-*]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          items.push(`<li>${renderInline(lines[i].replace(/^\s*[-*]\s+/, ''))}</li>`);
          i += 1;
        }
        out.push(`<ul>${items.join('')}</ul>`);
        continue;
      }

      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(`<li>${renderInline(lines[i].replace(/^\s*\d+\.\s+/, ''))}</li>`);
          i += 1;
        }
        out.push(`<ol>${items.join('')}</ol>`);
        continue;
      }

      const paraLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !lines[i].startsWith('```') &&
        !lines[i].startsWith('>') &&
        !/^(#{1,4})\s+/.test(lines[i]) &&
        !/^\s*[-*]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i])
      ) {
        paraLines.push(lines[i]);
        i += 1;
      }
      out.push(`<p>${renderInline(paraLines.join('\n')).replace(/\n/g, '<br>')}</p>`);
    }

    return out.join('\n');
  }

  function parseSseFrames(buffer) {
    const normalized = String(buffer || '').replace(/\r\n/g, '\n');
    const parts = normalized.split('\n\n');
    const rest = parts.pop() || '';
    const events = [];
    for (const block of parts) {
      if (!block.trim()) continue;
      let event = 'message';
      const dataLines = [];
      for (const line of block.split('\n')) {
        if (line.startsWith('event:')) {
          event = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
      if (dataLines.length > 0) {
        events.push({ event, data: dataLines.join('\n') });
      }
    }
    return { events, rest };
  }

  return {
    escapeHtml,
    renderInline,
    renderMarkdown,
    parseSseFrames,
  };
});
