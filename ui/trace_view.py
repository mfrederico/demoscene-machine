"""Watch the model work: what it fired, what came out, and what the CPU answered.

    .venv/bin/python ui/trace_view.py apps/myapp          # then open http://localhost:8765
    .venv/bin/python ui/trace_view.py apps/myapp --watch  # only watch a chat that runs in a terminal
    .venv/bin/python ui/trace_view.py apps/asm --asm      # the assembly shell (asm/boot.py): a demo written as assembly

It starts the chat shell (ui/chat.py) on the app folder itself and puts it in the page, so there is
one thing to run. Three windows:

    window 1            the chat: what you ask and what the shell answers, with everything said
                        before (it is kept in the app folder, `.chat.log`). Up and down bring back
                        earlier lines, as in the terminal; the box is an ordinary text field.
    window 2, top       the raw records, one line per position that fired: kind parent variant ref
    window 2, bottom    what they amount to: the page as a tree, or the wires in words
    window 3            the CPU's reply to each record, on the same line as the record it answers,
                        and at the end two last passes: is what came out a valid page, and the
                        viewer's linter (records-view --lint): is there anything on it that would
                        do nothing, such as a button wired to nothing or a detail no row can reach
    RUN                 lit when the model finished, the page is valid and the linter found no error:
                        opens that page in the viewer (gui/), where it runs

A refused record stays in the list, struck through, with the reason beside it; the record the model
sent in its place is the next line. This program does not load the model: the chat shell does, as
a child of this one, and what it fires is read from `.trace.json`, which the chat writes. With
--watch no chat is started (do not run two on one GPU) and window 1 says so.
"""
import http.server
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import threading
import urllib.parse

VIEWER = pathlib.Path(__file__).resolve().parents[1] / "gui/target/release/records-view"

PAGE = r"""<!doctype html><meta charset="utf-8"><title>records trace</title>
<style>
  :root { --ink:#0f172a; --mute:#64748b; --line:#e2e8f0; --bad:#b91c1c; --ok:#15803d; --bg:#f8fafc; }
  * { box-sizing:border-box } html,body { height:100%; margin:0 }
  body { font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace; color:var(--ink); background:var(--bg); display:grid; grid-template-rows:auto 1fr; }
  header { padding:8px 14px; border-bottom:1px solid var(--line); background:#fff; display:flex; gap:14px; align-items:baseline; flex-wrap:wrap }
  header b { font-size:14px } header .req { color:var(--mute); white-space:pre-wrap; flex:1; min-width:200px }
  #run { font:inherit; font-weight:700; padding:4px 14px; border-radius:6px; border:1px solid #15803d; background:#16a34a; color:#fff; cursor:pointer }
  #run:disabled { background:#e2e8f0; border-color:#cbd5e1; color:#94a3b8; cursor:not-allowed } #ran { color:var(--mute) }
  select { font:inherit; padding:2px 4px; max-width:46ch }
  main { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1.2fr) minmax(0,.9fr); gap:1px; background:var(--line); min-height:0 }
  #chat { display:grid; grid-template-rows:auto 1fr auto; overflow:hidden }
  #log { overflow:auto; padding:8px 14px; white-space:pre-wrap; word-break:break-word }
  #log .in { color:#1d4ed8; font-weight:600; margin-top:6px } #log .sys { color:var(--mute); font-style:italic } #log .old { opacity:.55 }
  #log .warn { color:#92400e } #log .err { color:var(--bad) }
  #ask { display:flex; gap:8px; align-items:center; padding:8px 14px; border-top:1px solid var(--line); background:#fff }
  #ask label { color:var(--mute); white-space:nowrap } #ask input { flex:1; min-width:0; font:inherit; padding:6px 8px; border:1px solid #cbd5e1; border-radius:6px; outline:none }
  #ask input:focus { border-color:#1d4ed8 } #ask .busy { color:var(--mute) }
  .col { display:grid; grid-template-rows:1fr 1fr; gap:1px; background:var(--line); min-height:0 }
  .col.one { grid-template-rows:1fr }
  section { background:#fff; overflow:auto; min-height:0 }
  h2 { position:sticky; top:0; margin:0; padding:6px 14px; font-size:11px; letter-spacing:.06em; text-transform:uppercase; color:var(--mute); background:#fff; border-bottom:1px solid var(--line) }
  .row { display:grid; grid-template-columns:3.5ch 10ch 4ch 4ch 4ch 1fr; gap:10px; padding:1px 14px; height:21px; white-space:nowrap }
  .row.head { color:var(--mute) } .row .n { color:var(--mute); text-align:right } .row .num { text-align:right }
  .row.bad span:not(.n) { text-decoration:line-through; color:var(--bad) } .row .w { color:var(--mute); overflow:hidden; text-overflow:ellipsis }
  .rep { padding:1px 14px; height:21px; white-space:nowrap; display:flex; gap:10px } .rep .n { color:var(--mute); width:3.5ch; text-align:right }
  .rep.ok { color:var(--ok) } .rep.bad { color:var(--bad); font-weight:600 }
  .rep.head { color:var(--mute) } .rep.end, .row.end { color:#92400e }
  .row.a { grid-template-columns:4ch 8ch 5ch 5ch 5ch 9ch 3ch } .row.a .n, .rep.a .n { width:4ch }
  .rep.mach { color:#1d4ed8; font-weight:600 } .lab { color:#6d28d9 } .dir { color:#9a3412 }
  pre { margin:0; padding:8px 14px; font:inherit; white-space:pre-wrap }
  .k { color:#1d4ed8 } .t { color:#9a3412 } .r { color:#6d28d9 } .c { color:var(--mute) }
  .final { margin:10px 14px; padding:8px 10px; border:1px solid var(--line); border-radius:6px }
  .final.ok { border-color:#86efac; background:#f0fdf4; color:var(--ok) } .final.bad { border-color:#fca5a5; background:#fef2f2; color:var(--bad) }
  .final.warn { border-color:#fcd34d; background:#fffbeb; color:#92400e }
  .lint { display:flex; gap:10px; padding-top:4px; white-space:normal } .lint .n { width:3.5ch; text-align:right; opacity:.7; flex:none }
  .lint.error { color:var(--bad) } .lint.warning { color:#92400e }
  .final.run { color:var(--mute) } .stats { color:var(--mute); padding:0 14px 10px }
</style>
<header><b>records trace</b><select id="pick"></select><span class="req" id="req"></span><span id="ran"></span><button id="run" disabled>RUN &#9654;</button></header>
<main>
  <section id="chat"><h2>Window 1 &middot; what are we building</h2><div id="log"></div>
    <div id="ask"><label id="who">&gt;</label><input id="line" autocomplete="off" spellcheck="false" placeholder="name: what the page should be    /wire name: what its parts do    /pages"><span class="busy" id="busy"></span></div></section>
  <div class="col">
    <section id="s-rec"><h2>Window 2 &middot; raw records fired from the middle layer</h2><div id="rec"></div></section>
    <section><h2>Window 2 &middot; what they amount to</h2><pre id="out"></pre></section>
  </div>
  <div class="col one">
    <section id="s-rep"><h2>Window 3 &middot; the CPU's reply to each record</h2><div id="rep"></div><div id="fin"></div></section>
  </div>
</main>
<script>
const $ = id => document.getElementById(id), esc = s => String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
let runs = [], shown = -1, follow = true, last = '';
function tree(t) {                       // the accepted records, indented under their parents
  const depth = [];
  return t.map((x, i) => {
    depth[i] = i ? depth[x[1]] + 1 : 0;
    const ref = x[3] ? ` <span class="r">&rarr; ${x[3]}${t[x[3]] ? ' ' + esc(t[x[3]][4] || t[x[3]][0]) : ''}</span>` : '';
    const v = x[2] ? `<span class="c">:${x[2]}</span>` : '';
    return `<span class="c">${String(i).padStart(2)}</span> ${'  '.repeat(depth[i])}<span class="k">${x[0]}</span>${v}${x[4] ? ' <span class="t">"' + esc(x[4]) + '"</span>' : ''}${ref}`;
  }).join('\n');
}
function asmLine(t) {                    // one line of assembly, coloured
  t = esc(t);
  if (/^\.L\d+:/.test(t)) return `<span class="lab">${t}</span>`;
  if (!t.startsWith(' ')) return `<span class="dir">${t}</span>`;
  return t.replace(/^(\s+)(\S+)/, '$1<span class="k">$2</span>').replace(/(\.L\d+)/g, '<span class="lab">$1</span>').replace(/(#.*)$/, '<span class="c">$1</span>');
}
function drawAsm(r) {
  $('req').textContent = r.request.split('\n')[0];
  line.placeholder = 'a number: test demo N    +N: keep the machine    ref N: reference, no model    show N    play NAME';
  document.querySelector('#s-rep h2').textContent = "Window 3 \u00b7 the assembler's reply to each line, and the machine's";
  $('rec').innerHTML = '<div class="row a head"><span class="n">#</span><span>op</span><span>rd</span><span>rs1</span><span>rs2</span><span>imm</span><span>lab</span></div>' +
    r.events.map(e => `<div class="row a ${e.ok ? '' : 'bad'}"><span class="n">${e.n + 1}</span><span>${esc(e.rec[0])}</span><span>${e.rec[1]}</span><span>${e.rec[2]}</span><span>${e.rec[3]}</span><span>${e.rec[4]}</span><span>${e.rec[5]}</span></div>`).join('');
  $('rep').innerHTML = '<div class="rep a head"><span class="n">#</span><span>the assembler, or the machine</span></div>' +
    r.events.map(e => `<div class="rep a ${!e.ok ? 'bad' : e.reply === 'ok' ? 'ok' : 'mach'}"><span class="n">${e.n + 1}</span><span>${esc(e.reply)}</span></div>`).join('');
  const out = $('out'), low = out.parentElement, stuck = low.scrollHeight - low.scrollTop - low.clientHeight < 60;
  out.innerHTML = r.events.filter(e => e.ok).map(e => asmLine(e.text)).join('\n');
  if (follow && stuck) low.scrollTop = low.scrollHeight;
  const bad = r.events.filter(e => !e.ok).length, e = r.end;
  $('fin').innerHTML = !e ? '<div class="final run">running &hellip;</div>' :
    `<div class="final ${e.valid ? 'ok' : 'bad'}">final pass${e.valid ? '' : ' failed'}:<br>${e.said.map(esc).join('<br>')}</div>` +
    `<div class="stats">${r.events.length} lines fired, ${r.events.length - bad} accepted, ${bad} refused &middot; ${e.positions} positions &middot; ${e.secs}s &middot; saved as ${esc(e.file)}</div>`;
  $('run').disabled = !(e && e.valid);
  $('run').title = !e ? 'still running' : e.valid ? 'assemble the saved listing again and run it on a fresh machine, without the model' : 'the final pass failed';
  if (follow) for (const id of ['s-rec', 's-rep']) $(id).scrollTop = $(id).scrollHeight;
}
function draw() {
  const r = runs[shown]; if (!r) return;
  if (r.what === 'asm') return drawAsm(r);
  const what = {page:'page', wire:'wires', model:'data model'}[r.what] || r.what;
  $('req').textContent = `${what}: ${r.request}`;
  const words = {}; if (r.end && r.what !== 'wire') r.end.tree.forEach((x, i) => words[i] = x[4]);
  $('rec').innerHTML = '<div class="row head"><span class="n">#</span><span>kind</span><span class="num">par</span><span class="num">var</span><span class="num">ref</span><span>words</span></div>' +
    r.events.map(e => `<div class="row ${e.reply === 'ok' ? '' : e.rec[0] === 'END' ? 'end' : 'bad'}"><span class="n">${e.n}</span><span>${esc(e.rec[0])}</span><span class="num">${e.rec[1]}</span><span class="num">${e.rec[2]}</span><span class="num">${e.rec[3]}</span><span class="w">${e.reply === 'ok' && words[e.n] ? esc(words[e.n]) : ''}</span></div>`).join('');
  $('rep').innerHTML = '<div class="rep head"><span class="n">#</span><span>reply</span></div>' +
    r.events.map(e => `<div class="rep ${e.reply === 'ok' ? 'ok' : e.rec[0] === 'END' ? 'end' : 'bad'}"><span class="n">${e.n}</span><span>${esc(e.reply)}</span></div>`).join('');
  const bad = r.events.filter(e => e.reply !== 'ok').length;
  if (!r.end) {
    $('fin').innerHTML = '<div class="final run">running &hellip;</div>'; $('out').innerHTML = '<span class="c">(still firing)</span>';
  } else {
    const e = r.end, good = e.valid && e.ended;
    const say = !e.ended ? 'did not finish: the model never fired END' : e.valid ? (r.what === 'model' ? 'finished' : 'final pass: a valid page') : 'final pass failed: ' + esc(e.why);
    $('fin').innerHTML = `<div class="final ${good ? 'ok' : 'bad'}">${say}</div><div class="stats">${r.events.length} fired, ${r.events.length - bad} accepted, ${bad} refused &middot; ${e.positions} positions &middot; ${e.secs}s</div>`;
    const L = e.lint || [], errs = L.filter(x => x[1] === 'error').length;
    $('fin').innerHTML += e.lint === null || e.lint === undefined ? '' :
      `<div class="final ${errs ? 'bad' : L.length ? 'warn' : 'ok'}">lint (what the viewer would do with it): ${L.length ? errs + ' error' + (errs === 1 ? '' : 's') + ', ' + (L.length - errs) + ' warning' + (L.length - errs === 1 ? '' : 's') : 'nothing to report'}` +
      L.map(x => `<div class="lint ${x[1]}"><span class="n">${esc(x[0].split(':')[1])}</span><span>${esc(x[1])}: ${esc(x[2])}</span></div>`).join('') + '</div>';
    $('out').innerHTML = (e.told.length ? e.told.map(x => '<span class="k">wire</span>  ' + esc(x)).join('\n') + '\n\n<span class="c">the page after wiring</span>\n' : '') + tree(e.tree);
  }
  // RUN: only when it "compiles": the model finished, a valid page came out, and the linter found no error
  const e = r.end, errs = e && (e.lint || []).filter(x => x[1] === 'error').length;
  const good = e && e.ended && e.valid && !errs && r.what !== 'model';
  $('run').disabled = !good;
  $('run').title = good ? 'open this page in the viewer' : !e ? 'still running' : r.what === 'model' ? 'a data model has no page to run' :
    !e.ended ? 'the model did not finish' : !e.valid ? 'the final pass failed' : 'the linter found an error';
  if (follow) for (const id of ['s-rec', 's-rep']) $(id).scrollTop = $(id).scrollHeight;
}
$('s-rec').onscroll = () => { $('s-rep').scrollTop = $('s-rec').scrollTop; };      // the two lists move together: a reply stays beside its record
$('s-rep').onscroll = () => { $('s-rec').scrollTop = $('s-rep').scrollTop; };
$('run').onclick = async () => {
  const r = runs[shown]; if (!r) return;
  if (r.what === 'asm') { await fetch('say', {method:'POST', body:'play ' + r.end.file}); $('ran').textContent = 'playing ' + r.end.file; setTimeout(() => { $('ran').textContent = ''; }, 6000); return; }
  const page = r.what === 'wire' ? ((r.end.lint || [])[0] || [''])[0].split(':')[0] || r.page || '' : r.name;
  $('ran').textContent = 'starting ...';
  try { $('ran').textContent = await (await fetch('run?page=' + encodeURIComponent(r.page || page), {method:'POST'})).text(); }
  catch (e) { $('ran').textContent = 'could not reach the trace server'; }
  setTimeout(() => { $('ran').textContent = ''; }, 6000);
};
// ---- window 1: the chat
let seen = 0, hist = [], at = -1, draft = '';
const line = $('line'), log = $('log');
function put(l) {
  const d = document.createElement('div');
  d.className = l.kind + (l.old ? ' old' : '') + (/^\s*warning/.test(l.text) ? ' warn' : /^\s*error|Traceback|Error:/.test(l.text) ? ' err' : '');
  d.textContent = l.kind === 'in' ? '> ' + l.text : l.text;
  log.appendChild(d);
  if (l.kind === 'in' && l.text.trim() && hist[hist.length - 1] !== l.text) hist.push(l.text);
}
async function chat() {
  try {
    const c = await (await fetch('chat?from=' + seen, {cache:'no-store'})).json();
    const stuck = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
    c.lines.forEach(put); seen = c.n;
    if (c.lines.length && stuck) log.scrollTop = log.scrollHeight;
    $('who').textContent = c.prompt || '>';
    $('busy').textContent = c.watch ? 'watching only' : !c.alive ? 'the chat has stopped' : c.ready ? '' : 'working ...';
    line.disabled = c.watch || !c.alive;
  } catch (e) { $('busy').textContent = 'no trace server'; }
  setTimeout(chat, 300);
}
line.onkeydown = async ev => {
  if (ev.key === 'Enter' && line.value.trim()) {
    const text = line.value; line.value = ''; at = -1; draft = '';
    await fetch('say', {method:'POST', body:text});
    log.scrollTop = log.scrollHeight;
  } else if (ev.key === 'ArrowUp' && hist.length) {
    if (at < 0) { draft = line.value; at = hist.length; }
    at = Math.max(0, at - 1); line.value = hist[at]; ev.preventDefault();
  } else if (ev.key === 'ArrowDown' && at >= 0) {
    at += 1; line.value = at >= hist.length ? draft : hist[at]; if (at >= hist.length) at = -1; ev.preventDefault();
  }
};
chat(); line.focus();
$('pick').onchange = () => { shown = +$('pick').value; follow = shown === runs.length - 1; draw(); };
async function tick() {
  try {
    const txt = await (await fetch('trace', {cache:'no-store'})).text();
    if (txt !== last) {
      last = txt; runs = JSON.parse(txt);
      if (follow || shown < 0) shown = runs.length - 1;
      $('pick').innerHTML = runs.map((r, i) => `<option value="${i}" ${i === shown ? 'selected' : ''}>${i + 1}. ${esc(r.what)}: ${esc(r.request.slice(0, 40))}</option>`).join('');
      draw();
    }
  } catch (e) {}
  setTimeout(tick, 400);
}
tick();
</script>
"""


class Chat:
    """The chat shell (ui/chat.py) as a child of this program: lines go to it, what it prints comes back."""

    def __init__(self, app, watch=False, asm=False):
        self.app, self.watch, self.lock = app, watch, threading.Lock()
        self.file, self.lines, self.prompt, self.proc = app / ".chat.log", [], "", None
        if self.file.exists():                                 # what was said before, so it can be scrolled back to
            for l in self.file.read_text().splitlines()[-400:]:
                try:
                    self.lines.append(dict(json.loads(l), old=True))
                except ValueError:
                    pass
        if watch:
            return self.add("sys", "watching only: the chat runs in a terminal (ui/chat.py). Start this without --watch to type here.")
        self.add("sys", f"starting the chat on {app}: loading the model ...")
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        shell = [str(pathlib.Path(__file__).parents[1] / "asm/boot.py"), str(app)] if asm else [str(pathlib.Path(__file__).with_name("chat.py")), str(app), "--no-view"]
        self.proc = subprocess.Popen([sys.executable, *shell, *[x for x in sys.argv if x == "--headless"]], env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(app / ".chat.err", "w"), start_new_session=True)
        threading.Thread(target=self.read, daemon=True).start()

    def add(self, kind, text):
        with self.lock:
            self.lines.append(dict(kind=kind, text=text))
            if kind != "sys":
                with open(self.file, "a") as f:
                    f.write(json.dumps(dict(kind=kind, text=text)) + "\n")

    def read(self):
        buf = b""
        while True:
            got = os.read(self.proc.stdout.fileno(), 65536)
            if not got:
                break
            buf += got
            *whole, buf = buf.split(b"\n")
            for l in whole:
                self.prompt = ""
                self.add("out", l.decode(errors="replace").rstrip("\r"))
            tail = buf.decode(errors="replace")
            if tail.endswith("> "):                            # the shell is waiting: what it shows is the page it is on
                self.prompt, buf = tail.strip(), b""
        err = (self.app / ".chat.err").read_text()[-1500:]
        self.prompt = ""
        self.add("sys", "the chat has stopped." + (" Its last words:\n" + err if "Traceback" in err or "Error" in err else ""))

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def say(self, text):
        text = text.replace("\r", " ").replace("\n", " ").strip()
        if not text or not self.alive():
            return "the chat is not running"
        self.add("in", text)
        self.prompt = ""
        self.proc.stdin.write((text + "\n").encode())
        self.proc.stdin.flush()
        return "ok"

    def since(self, start):
        with self.lock:
            return dict(lines=self.lines[start:], n=len(self.lines), ready=bool(self.prompt), prompt=self.prompt, alive=self.alive(), watch=self.watch)

    def stop(self):
        if self.alive():
            self.proc.terminate()


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    app = pathlib.Path(args[0] if args else "apps/myapp")
    port = int(next((x.split("=")[1] for x in sys.argv if x.startswith("--port=")), 8765))

    app.mkdir(parents=True, exist_ok=True)
    running = {}                                               # page -> the viewer this server started for it
    chat = Chat(app, watch="--watch" in sys.argv, asm="--asm" in sys.argv)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            url = urllib.parse.urlparse(self.path)
            if url.path.rstrip("/").endswith("trace"):
                f = app / ".trace.json"
                body, kind = (f.read_bytes() if f.exists() else b"[]"), "application/json"
            elif url.path.rstrip("/").endswith("chat"):
                start = int(urllib.parse.parse_qs(url.query).get("from", ["0"])[0] or 0)
                body, kind = json.dumps(chat.since(start)).encode(), "application/json"
            else:
                body, kind = PAGE.encode(), "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):                                     # RUN: open the page in the viewer
            url = urllib.parse.urlparse(self.path)
            page = urllib.parse.parse_qs(url.query).get("page", [""])[0]
            if url.path.rstrip("/").endswith("say"):
                n = min(int(self.headers.get("Content-Length") or 0), 4000)
                said, code = chat.say(self.rfile.read(n).decode(errors="replace")), 200
            elif not url.path.rstrip("/").endswith("run"):
                said, code = "no such thing", 404
            elif not VIEWER.exists():
                said, code = "the viewer is not built: cd gui && cargo build --release", 200
            elif not re.fullmatch(r"[\w-]{1,64}", page) or not (app / f"{page}.records").exists():
                said, code = f"no page called {page!r} in {app}", 200
            else:
                old = running.get(page)
                if old is not None and old.poll() is None:
                    said = f"{page} is already open in the viewer (it follows the records as they change)"
                else:
                    running[page] = subprocess.Popen([str(VIEWER), str(app), page], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                                     stderr=subprocess.DEVNULL, start_new_session=True)
                    said = f"opened {page} in the viewer"
                code = 200
            body = said.encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    print(f"{app}: http://localhost:{port}")
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))   # stopped from outside: take the chat down too
    try:
        http.server.ThreadingHTTPServer(("localhost", port), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        chat.stop()


if __name__ == "__main__":
    main()
