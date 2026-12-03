import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { Check, Copy } from "lucide-react";

interface CodeBlockProps {
  code: string;
  language?: string;
  title?: string;
  /** Allow long lines to wrap instead of scroll (for prompts/prose-like blocks) */
  wrap?: boolean;
  /** Reveal the file one top-level block at a time, once, when it enters the viewport */
  reveal?: boolean;
}

/* ---------- zero-dependency highlighter (yaml / json / bash / prompt) ----------
   Token roles follow the SURUS Intelligence Layer code block, light mode
   (surus-lat/brand, intelligence-layers-platform/platform.css). */

type Kind = "key" | "str" | "num" | "lit" | "com" | "punc" | "cmd" | "flag" | "url";

const tok = (kind: Kind, text: string, k: number) => (
  <span key={k} className={`tok-${kind}`}>
    {text}
  </span>
);

/** Split `value  # comment` at the first # outside quotes that follows whitespace. */
const splitComment = (s: string): [string, string] => {
  let q: string | null = null;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (q) {
      if (c === q) q = null;
    } else if (c === '"' || c === "'") q = c;
    else if (c === "#" && (i === 0 || /\s/.test(s[i - 1]))) return [s.slice(0, i), s.slice(i)];
  }
  return [s, ""];
};

const scalar = (v: string, k: number): ReactNode => {
  const t = v.trim();
  if (!t) return v;
  const at = v.indexOf(t);
  const kind: Kind = /^-?\d+(\.\d+)?$/.test(t) ? "num" : /^(true|false|null|~)$/.test(t) ? "lit" : "str";
  return (
    <span key={k}>
      {v.slice(0, at)}
      {tok(kind, t, 0)}
      {v.slice(at + t.length)}
    </span>
  );
};

// Literal class names so Tailwind keeps them (it drops classes built from template strings).
const KEY_LEVEL = ["tok-key tok-key-0", "tok-key tok-key-1", "tok-key tok-key-2"];

const yamlLine = (line: string): ReactNode[] => {
  const [body, comment] = splitComment(line);
  const out: ReactNode[] = [];
  const m = body.match(/^(\s*)(- )?([^\s:#][^:#]*?)(:)(\s.*|$)/);
  if (m) {
    out.push(m[1]);
    if (m[2]) out.push(tok("punc", m[2], 1));
    // Depth drives emphasis: top-level sections (benchmark, program, scoring...) are the
    // reader's map, the second level is the contract, deeper levels recede.
    const depth = Math.min(Math.floor(m[1].length / 2), 2);
    if (depth === 0 && !m[5].trim()) {
      out.push(
        <span key={2} className="tok-key tok-key-sec">
          {m[3] + m[4]}
        </span>,
        m[5],
      );
    } else {
      out.push(
        <span key={2} className={KEY_LEVEL[depth]}>
          {m[3]}
        </span>,
        tok("punc", m[4], 3),
        scalar(m[5], 4),
      );
    }
  } else if (body.trim()) out.push(scalar(body, 5));
  else out.push(body);
  if (comment) out.push(tok("com", comment, 6));
  return out;
};

const jsonLine = (line: string): ReactNode[] => {
  const out: ReactNode[] = [];
  const re = /("(?:[^"\\]|\\.)*")(\s*:)?|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|\b(true|false|null)\b|([{}[\],])/g;
  let last = 0;
  let k = 0;
  for (let m; (m = re.exec(line)); ) {
    if (m.index > last) out.push(line.slice(last, m.index));
    if (m[1] !== undefined) {
      out.push(tok(m[2] ? "key" : "str", m[1], k++));
      if (m[2]) out.push(tok("punc", m[2], k++));
    } else if (m[3] !== undefined) out.push(tok("num", m[3], k++));
    else if (m[4] !== undefined) out.push(tok("lit", m[4], k++));
    else out.push(tok("punc", m[5], k++));
    last = re.lastIndex;
  }
  if (last < line.length) out.push(line.slice(last));
  return out;
};

const bashLine = (line: string, continued: boolean): ReactNode[] => {
  if (/^\s*#/.test(line)) return [tok("com", line, 0)];
  const out: ReactNode[] = [];
  let first = !continued;
  line.split(/(\s+)/).forEach((part, k) => {
    if (!part || /^\s+$/.test(part)) return void out.push(part);
    if (first) {
      first = false;
      return void out.push(tok("cmd", part, k));
    }
    if (part === "\\") return void out.push(tok("punc", part, k));
    if (/^--?[\w-]+/.test(part)) return void out.push(tok("flag", part, k));
    out.push(part);
  });
  return out;
};

const promptLine = (line: string): ReactNode[] =>
  line.split(/(https?:\/\/[^\s)]+)/).map((p, k) => (/^https?:\/\//.test(p) ? tok("url", p, k) : p));

/* Reveal timing: one beat per top-level YAML block (benchmark, program, scoring,
   data, ai-system) so the reader gets the file's map first; a short cascade inside
   each block. Brand motion: stagger ~40ms, everything settled in about 1s. */
const BLOCK_BEAT = 120;
const LINE_STEP = 12;

const highlight = (code: string, language: string): ReactNode[] => {
  const lines = code.split("\n");
  let block = -1;
  let inBlock = 0;
  return lines.map((line, i) => {
    if (/^\S/.test(line) && !line.startsWith("#")) {
      block += 1;
      inBlock = 0;
    } else inBlock += 1;
    const delay = Math.max(block, 0) * BLOCK_BEAT + Math.min(inBlock, 10) * LINE_STEP;
    let parts: ReactNode[];
    if (language === "yaml") parts = yamlLine(line);
    else if (language === "json") parts = jsonLine(line);
    else if (language === "bash") parts = bashLine(line, i > 0 && /\\\s*$/.test(lines[i - 1]));
    else parts = promptLine(line);
    return (
      <span key={i}>
        <span className="ln" style={{ "--d": `${delay}ms` } as CSSProperties}>
          {parts}
        </span>
        {i < lines.length - 1 ? "\n" : null}
      </span>
    );
  });
};

/* ---------- component ---------- */

const CodeBlock = ({ code, language = "bash", title, wrap = false, reveal = false }: CodeBlockProps) => {
  const [copied, setCopied] = useState(false);
  const [shown, setShown] = useState(!reveal);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (shown) return;
    const el = ref.current;
    if (!el || typeof IntersectionObserver === "undefined") {
      setShown(true);
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setShown(true);
          io.disconnect();
        }
      },
      { rootMargin: "0px 0px -10% 0px", threshold: 0.2 },
    );
    io.observe(el);
    return () => io.disconnect();
  }, [shown]);

  const handleCopy = async () => {
    await navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div ref={ref} className="code-panel" data-reveal={reveal ? (shown ? "in" : "out") : undefined}>
      <div className="code-head">
        <span className="code-title">{title ?? language}</span>
        <div className="flex items-center gap-2">
          <span className="code-lang">{language}</span>
          <button
            type="button"
            onClick={handleCopy}
            className="code-copy"
            data-copied={copied || undefined}
            aria-label={copied ? "Copied to clipboard" : `Copy ${title ?? language}`}
          >
            <span className="code-copy-icon" aria-hidden>
              <Copy className="h-3.5 w-3.5" />
              <Check className="h-3.5 w-3.5" />
            </span>
            <span className="code-copy-label" aria-hidden>
              <span>Copy</span>
              <span>Copied</span>
            </span>
          </button>
        </div>
      </div>
      <pre className={`code-body ${wrap ? "whitespace-pre-wrap break-words" : ""}`}>
        <code>{highlight(code, language)}</code>
      </pre>
    </div>
  );
};

export default CodeBlock;
