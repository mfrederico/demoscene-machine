//! A native window that draws UI records as they arrive, and runs the tool they describe.
//!
//! The model's write head fires one record per component (kind, parent, variant, ref) and the CPU
//! validates each one (ui/uilib.py, ui/applib.py). Accepted records are appended to a stream file,
//! one per line:
//!
//!     kind <tab> parent <tab> variant <tab> ref <tab> words
//!
//! This program watches that file and rebuilds the window from it, so it fills in while the model
//! is still working. Records that describe data (table, field) and wiring (a control's field, a
//! save button's form, a list's table) are run by the small fixed runtime here: rows are kept in
//! an SQLite file and every list and figure is redrawn from it. Nothing the model produces is code.
//!
//! `api` records are HTTP addresses. The runtime fetches the ones that are read from (once or on
//! a timer) and posts a form's values to the ones that are sent to. Three rules, none of them in
//! the model's hands:
//!   - this computer (localhost) may be contacted freely; any other host is named in a bar at the
//!     top of the window and nothing is sent to it until Allow is pressed;
//!   - keys never appear in records. ~/.config/records-view/keys holds lines `host:port file`,
//!     and a request to that host carries `Authorization: Bearer <contents of file>`;
//!   - only http and https, and nothing but GET for reading and a JSON POST for sending.
//!
//!     cargo run --release -- /dev/shm/ui_records.txt
//!
//! Given a folder instead of a file, it shows an app: every `name.records` file in the folder is a
//! page, the title bar lists them, and a link whose words are the name of a page opens that page
//! ("Page 1" opens page1.records). It starts on `main`. Pages can be added while it runs.
//!
//!     cargo run --release -- apps/demo
//!
//! An app folder may hold `data.dsn`: one line naming a CSV file or an SQLite database. Tables are
//! then read from and saved to it. SQLite: a table record is the database table of that name
//! (made if missing, columns added as fields appear). CSV: the file is the table named after it;
//! the header row gives the columns. Any other table uses the store below.
//!
//! Rows are otherwise stored by table name in ~/.local/share/records-view/data.db (or $RECORDS_DB).

use gpui_kit::component::{
    alert::Alert,
    avatar::Avatar,
    button::{Button, ButtonVariants},
    checkbox::Checkbox,
    date_picker::{DatePicker, DatePickerState},
    input::{Input, InputState},
    label::Label,
    scroll::ScrollableElement,
    select::{Select, SelectState},
    notification::Notification,
    separator::Separator,
    sidebar::{Sidebar, SidebarMenu, SidebarMenuItem},
    table::{Column, ColumnSort, DataTable, TableDelegate, TableEvent, TableState},
    tag::Tag,
};
use gpui_kit::base::Date;
use gpui_kit::component::{IndexPath, Sizable, TitleBar, WindowExt};
use gpui_kit::*;
use std::{
    collections::{HashMap, HashSet},
    io::Read,
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

mod lint;

#[derive(Clone, PartialEq)]
struct Rec {
    kind: String,
    parent: usize,
    variant: usize,
    refr: usize,
    text: String,
}

fn load(path: &str) -> Vec<Rec> {
    let Ok(s) = std::fs::read_to_string(path) else { return vec![] };
    s.lines()
        .filter_map(|l| {
            let mut f = l.splitn(5, '\t');
            Some(Rec {
                kind: f.next()?.to_string(),
                parent: f.next()?.parse().ok()?,
                variant: f.next()?.parse().ok()?,
                refr: f.next()?.parse().ok()?,
                text: f.next().unwrap_or("").to_string(),
            })
        })
        .collect()
}

struct Page {
    path: String,
    pages: Vec<String>,        // an app folder's pages; empty when showing a single file
    current: String,
    recs: Vec<Rec>,
    inputs: HashMap<usize, Entity<InputState>>,
    selects: HashMap<usize, (Vec<SharedString>, Entity<SelectState<Vec<SharedString>>>)>,
    checks: HashMap<usize, bool>,
    dates: HashMap<usize, Entity<DatePickerState>>,
    grids: HashMap<usize, Entity<TableState<Grid>>>,
    selected: HashMap<String, i64>,   // table name -> the row picked in a list
    loaded: HashMap<usize, Option<i64>>, // an editing form -> the row its controls were last filled from
    narrowed: String,                 // what the search boxes and filters held at the last tick
    db: rusqlite::Connection,
    // the HTTP side: what each address last returned, when it was last asked, what is in flight
    fetched: HashMap<String, Vec<serde_json::Value>>,
    pictures: HashMap<String, Arc<RenderImage>>,
    asked: HashMap<String, Instant>,
    flying: HashSet<String>,
    allowed: HashSet<String>,
    blocked: HashSet<String>,
    last: String,
    changed: Instant,
    tx: mpsc::Sender<Msg>,
    rx: mpsc::Receiver<Msg>,
}

enum Msg {
    Json(String, Result<Vec<u8>, String>),
    Picture(String, Result<Arc<RenderImage>, String>),
    Sent(String),
}

/// `host:port` of a URL, and whether it is this computer.
fn host_of(url: &str) -> Option<(String, bool)> {
    let rest = url.strip_prefix("http://").or_else(|| url.strip_prefix("https://"))?;
    let hp = rest.split(['/', '?', '#']).next()?.to_lowercase();
    let name = hp.rsplit_once(':').map(|(h, _)| h).unwrap_or(&hp).trim_matches(['[', ']']).to_string();
    let local = matches!(name.as_str(), "localhost" | "127.0.0.1" | "::1");
    (!hp.is_empty()).then_some((hp, local))
}

/// The key the user has filed for this host, if any (see the top of this file).
fn key_for(hostport: &str) -> Option<String> {
    let home = std::env::var("HOME").ok()?;
    let list = std::fs::read_to_string(format!("{home}/.config/records-view/keys")).ok()?;
    let file = list.lines().find_map(|l| {
        let (h, f) = l.trim().split_once(char::is_whitespace)?;
        (h == hostport).then(|| f.trim().to_string())
    })?;
    Some(std::fs::read_to_string(file).ok()?.trim().to_string())
}

fn request(url: &str, body: Option<String>) -> Result<(u16, Vec<u8>), String> {
    let (hostport, _) = host_of(url).ok_or("not an http address")?;
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(8)).redirects(0).build();
    let mut r = agent.request(if body.is_some() { "POST" } else { "GET" }, url);
    if let Some(k) = key_for(&hostport) {
        r = r.set("Authorization", &format!("Bearer {k}"));
    }
    let resp = match body {
        Some(b) => r.set("Content-Type", "application/json").send_string(&b),
        None => r.call(),
    };
    let resp = match resp {
        Ok(r) | Err(ureq::Error::Status(_, r)) => r,
        Err(e) => return Err(e.to_string()),
    };
    let (code, mut buf) = (resp.status(), vec![]);
    resp.into_reader().take(32 << 20).read_to_end(&mut buf).map_err(|e| e.to_string())?;
    Ok((code, buf))
}

/// The value at a dotted key (`lease.owner`) as the text a cell shows.
fn value_at(v: &serde_json::Value, key: &str) -> String {
    let mut v = v;
    for part in key.split('.') {
        match v.get(part) {
            Some(x) => v = x,
            None => return String::new(),
        }
    }
    match v {
        serde_json::Value::Null => String::new(),
        serde_json::Value::Bool(b) => if *b { "yes".into() } else { "no".into() },
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Number(n) => n.as_f64().map(number).unwrap_or_else(|| n.to_string()),
        other => other.to_string().chars().take(60).collect(),
    }
}

type Row = (i64, HashMap<String, String>);

fn open_db() -> rusqlite::Connection {
    let path = std::env::var("RECORDS_DB").unwrap_or_else(|_| {
        let dir = format!("{}/.local/share/records-view", std::env::var("HOME").unwrap_or_else(|_| ".".into()));
        std::fs::create_dir_all(&dir).ok();
        format!("{dir}/data.db")
    });
    let db = rusqlite::Connection::open(path).expect("open the data file");
    // one generic layout for every tool: the fields of a table can change from one generated tool to the next
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS rows(id INTEGER PRIMARY KEY AUTOINCREMENT, tbl TEXT NOT NULL);
         CREATE TABLE IF NOT EXISTS cells(row INTEGER NOT NULL, field TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY(row, field));",
    )
    .expect("prepare the data file");
    db
}

/// Where a table's rows live.
enum Source {
    Store,                       // the viewer's own store (above)
    Sqlite(rusqlite::Connection),
    Csv(String),
}

fn yes(v: &str) -> bool {
    matches!(v.trim().to_lowercase().as_str(), "yes" | "y" | "1" | "true" | "t")
}

fn ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// The database's own spelling of a table name, if it has that table.
fn real_table(db: &rusqlite::Connection, name: &str) -> Option<String> {
    db.query_row("SELECT name FROM sqlite_master WHERE type = 'table' AND lower(name) = lower(?1)", [name], |r| r.get(0)).ok()
}

/// -> [(column, declared type)]
fn columns(db: &rusqlite::Connection, table: &str) -> Vec<(String, String)> {
    let Ok(mut q) = db.prepare(&format!("PRAGMA table_info({})", ident(table))) else { return vec![] };
    q.query_map([], |r| Ok((r.get::<_, String>(1)?, r.get::<_, String>(2)?))).into_iter().flatten().flatten().collect()
}

/// Make the table if the database lacks it, and add any column a field needs.
fn prepare_table(db: &rusqlite::Connection, table: &str, fields: &[String]) {
    if real_table(db, table).is_none() {
        let cols = fields.iter().filter(|f| !f.eq_ignore_ascii_case(ID)).map(|f| ident(f) + " TEXT").collect::<Vec<_>>().join(", ");
        db.execute(&format!("CREATE TABLE {} ({} INTEGER PRIMARY KEY AUTOINCREMENT, {})", ident(table), ident(ID), cols), []).ok();
    }
    let have: Vec<String> = columns(db, table).into_iter().map(|(c, _)| c.to_lowercase()).collect();
    for f in fields.iter().filter(|f| !have.contains(&f.to_lowercase())) {
        db.execute(&format!("ALTER TABLE {} ADD COLUMN {} TEXT", ident(table), ident(f)), []).ok();
    }
}

/// A yes/no goes into a numeric or boolean column as 1/0, the way such a column already holds it.
fn sql_value(decl: &str, v: &str) -> String {
    let d = decl.to_uppercase();
    if (v == "yes" || v == "no") && (d.contains("INT") || d.contains("BOOL") || d.contains("NUM")) {
        return if v == "yes" { "1".into() } else { "0".into() };
    }
    v.to_string()
}

/// The column that says which row is which. It is never shown and never asked for: the viewer keeps
/// it, so a row is still the same row after others are deleted, sorted or edited by hand.
const ID: &str = "_id";

/// Where a file's id column is, adding it if the file has none (rows are then numbered as they
/// stand, from 1, which is what they were called before the column existed).
fn keyed(head: &mut Vec<String>, lines: &mut [Vec<String>]) -> usize {
    if let Some(at) = head.iter().position(|h| h.eq_ignore_ascii_case(ID)) {
        let mut top = lines.iter().filter_map(|l| l[at].trim().parse::<i64>().ok()).max().unwrap_or(0);
        for l in lines.iter_mut().filter(|l| l[at].trim().parse::<i64>().is_err()) {
            top += 1;                                         // a row someone added by hand, with no id yet
            l[at] = top.to_string();
        }
        return at;
    }
    head.push(ID.into());
    for (n, l) in lines.iter_mut().enumerate() {
        l.push((n + 1).to_string());
    }
    head.len() - 1
}

/// An id for a new row: later than every id there is, and never one that was used before
/// (it is the time in milliseconds, so deleting the newest row does not free its id).
fn fresh(lines: &[Vec<String>], at: usize) -> i64 {
    let top = lines.iter().filter_map(|l| l[at].trim().parse::<i64>().ok()).max().unwrap_or(0);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0);
    now.max(top + 1)
}

fn read_csv(file: &str) -> (Vec<String>, Vec<Vec<String>>) {
    let Ok(mut r) = csv::ReaderBuilder::new().flexible(true).from_path(file) else { return (vec![], vec![]) };
    let head: Vec<String> = r.headers().map(|h| h.iter().map(str::to_string).collect()).unwrap_or_default();
    let lines = r.records().flatten().map(|l| {
        let mut l: Vec<String> = l.iter().map(str::to_string).collect();
        l.resize(head.len(), String::new());
        l
    }).collect();
    (head, lines)
}

fn write_csv(file: &str, head: &[String], lines: &[Vec<String>]) -> bool {
    let tmp = format!("{file}.tmp");                          // written whole, then swapped in: a crash cannot leave half a file
    let done = (|| -> Result<(), Box<dyn std::error::Error>> {
        let mut w = csv::Writer::from_path(&tmp)?;
        w.write_record(head)?;
        for l in lines {
            w.write_record(l)?;
        }
        w.flush()?;
        Ok(())
    })();
    done.is_ok() && std::fs::rename(&tmp, file).is_ok()
}

/// What a `rows` record shows, for the kit's data table: click a heading to sort, drag its edge to resize.
struct Grid {
    page: WeakEntity<Page>,
    rec: usize,                    // the rows record
    table: String,
    fields: Vec<(String, usize)>,  // name, type
    raw: Vec<Row>,                 // as stored
    rows: Vec<Row>,                // as shown (sorted)
    live: bool,                    // stored rows can be ticked; what an address returned cannot
    delete: bool,
    sort: Option<(usize, ColumnSort)>,
    width: f32,                    // what the columns share out
}

impl Grid {
    fn order(&mut self) {
        self.rows = self.raw.clone();
        let Some((col, sort)) = self.sort else { return };
        let Some((f, ftype)) = self.fields.get(col).cloned() else { return };
        let (f, cell) = (f.to_lowercase(), |r: &Row, f: &str| r.1.get(f).cloned().unwrap_or_default());
        match sort {
            ColumnSort::Default => return,
            _ if ftype == 1 => {
                let n = |r: &Row| cell(r, &f).replace(',', "").parse::<f64>().unwrap_or(f64::MIN);
                self.rows.sort_by(|a, b| n(a).total_cmp(&n(b)));
            }
            _ => self.rows.sort_by_key(|r| cell(r, &f).to_lowercase()),
        }
        if sort == ColumnSort::Descending {
            self.rows.reverse();
        }
    }
}

impl TableDelegate for Grid {
    fn columns_count(&self, _: &App) -> usize {
        self.fields.len() + self.delete as usize
    }

    fn rows_count(&self, _: &App) -> usize {
        self.rows.len()
    }

    fn column(&self, col: usize, _: &App) -> Column {
        match self.fields.get(col) {
            // shared out so the whole table fits a card of the usual width; many columns scroll sideways
            Some((f, _)) => Column::new(f.clone(), f.clone()).sortable()
                .width(px(((self.width - if self.delete { 84. } else { 0. }) / self.fields.len().max(1) as f32).clamp(84., 320.))),
            None => Column::new("delete", "").width(px(84.)),
        }
    }

    fn perform_sort(&mut self, col: usize, sort: ColumnSort, _: &mut Window, cx: &mut Context<TableState<Self>>) {
        self.sort = Some((col, sort));
        self.order();
        cx.notify();
    }

    fn render_td(&mut self, row: usize, col: usize, _: &mut Window, _: &mut Context<TableState<Self>>) -> impl IntoElement {
        let Some((id, cells)) = self.rows.get(row) else { return div().into_any_element() };
        let (id, page, table) = (*id, self.page.clone(), self.table.clone());
        let Some((f, ftype)) = self.fields.get(col) else {
            return Button::new(SharedString::from(format!("delete-{}-{id}", self.rec))).ghost().small().label("Delete")
                .on_click(move |_, _, cx| {
                    page.update(cx, |p, cx| { p.delete(&table, id); cx.notify(); }).ok();
                })
                .into_any_element();
        };
        let value = cells.get(&f.to_lowercase()).cloned().unwrap_or_default();
        if *ftype == 3 && self.live {
            // a yes/no field is a live tick box: ticking it changes the stored row
            let f = f.clone();
            return Checkbox::new(SharedString::from(format!("tick-{}-{id}-{f}", self.rec))).checked(yes(&value))
                .on_change(move |on: &bool, _, cx| {
                    page.update(cx, |p, cx| { p.set(&table, id, &f, if *on { "yes" } else { "no" }); cx.notify(); }).ok();
                })
                .into_any_element();
        }
        div().child(value).into_any_element()
    }
}

fn number(x: f64) -> String {
    if x.fract() == 0.0 { format!("{x:.0}") } else { format!("{x:.2}") }
}

const BORDER: u32 = 0xcbd5e1;
const MUTED: u32 = 0x64748b;
const INK: u32 = 0x0f172a;

/// How a page is named in a link: "Page 1" and "page-1" both mean page1.
fn slug(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect()
}

impl Page {
    /// The record file on show: the path itself, or the current page of an app folder.
    fn file(&self) -> String {
        if std::path::Path::new(&self.path).is_dir() { format!("{}/{}.records", self.path, self.current) } else { self.path.clone() }
    }

    fn list_pages(&self) -> Vec<String> {
        let mut out: Vec<String> = std::fs::read_dir(&self.path).into_iter().flatten().flatten()
            .filter_map(|e| e.file_name().to_string_lossy().strip_suffix(".records").map(str::to_string))
            .collect();
        out.sort_by_key(|n| (n != "main", n.clone()));
        out
    }

    /// The page a link with these words opens, if the app has one.
    fn target(&self, words: &str) -> Option<String> {
        self.pages.iter().find(|p| slug(p) == slug(words)).cloned()
    }

    /// Open a page with the row picked in a list still picked, so the page can be about that row.
    fn carry(&mut self, page: String, cx: &mut Context<Self>) {
        let picked = self.selected.clone();
        self.go(page, cx);
        self.selected = picked;
    }

    fn go(&mut self, page: String, cx: &mut Context<Self>) {
        self.current = page;
        self.recs.clear();                                    // the next tick loads the new page
        self.inputs.clear();
        self.selects.clear();
        self.dates.clear();
        self.grids.clear();
        self.selected.clear();
        self.loaded.clear();
        self.checks.clear();
        cx.notify();
    }

    /// The rows behind a table or an address that is read from, by record number.
    fn rows_of(&self, rec: usize) -> Vec<Row> {
        if self.recs[rec].kind != "api" {
            return self.rows(&self.recs[rec].text);
        }
        let keys: Vec<String> = (1..self.recs.len())
            .filter(|&c| self.recs[c].parent == rec && self.recs[c].kind == "field")
            .map(|c| self.recs[c].text.clone())
            .collect();
        let got = self.fetched.get(&self.recs[rec].text).map(|v| v.as_slice()).unwrap_or(&[]);
        got.iter().enumerate().map(|(n, v)| (n as i64, keys.iter().map(|k| (k.to_lowercase(), value_at(v, k))).collect())).collect()
    }

    /// What the controls outside any form currently hold: (record, value).
    fn loose(&self, cx: &App) -> Vec<(usize, String)> {
        (1..self.recs.len()).filter(|&c| self.recs[c].refr != 0 && self.form_of(c).is_none()).filter_map(|c| {
            Some((c, match self.recs[c].kind.as_str() {
                "input" => self.inputs.get(&c)?.read(cx).value().to_string(),
                "select" => self.selects.get(&c)?.1.read(cx).selected_value().map(|v| v.to_string()).unwrap_or_default(),
                "checkbox" => if self.checks.get(&c).copied().unwrap_or(false) { "yes".into() } else { String::new() },
                _ => return None,
            }))
        }).collect()
    }

    /// The rows a list shows: all of the table's, less those the page's search box and filters rule out.
    fn shown(&self, table: usize, cx: &App) -> Vec<Row> {
        let mut rows = self.rows_of(table);
        for (c, value) in self.loose(cx) {
            let (to, value) = (self.recs[c].refr, value.trim().to_lowercase());
            if value.is_empty() || value == "all" {
                continue;
            }
            if to == table {
                rows.retain(|r| r.1.values().any(|v| v.to_lowercase().contains(&value)));
            } else if self.recs[to].parent == table && self.recs[to].kind == "field" {
                let f = self.recs[to].text.to_lowercase();
                rows.retain(|r| {
                    let v = r.1.get(&f).cloned().unwrap_or_default();
                    if self.recs[c].kind == "checkbox" { yes(&v) } else { v.to_lowercase() == value }
                });
            }
        }
        rows
    }

    /// The picked row's value of the field a heading or a line of text is bound to.
    fn bound(&self, field: usize) -> String {
        let table = self.recs[field].parent;
        let id = self.selected.get(&self.recs[table].text.to_lowercase());
        self.rows_of(table).into_iter().find(|r| Some(&r.0) == id)
            .and_then(|r| r.1.get(&self.recs[field].text.to_lowercase()).cloned()).unwrap_or_else(|| "-".into())
    }

    /// A button bound to a field, an option or a table was pressed: do that to the picked row.
    fn act(&mut self, to: usize, cx: &mut Context<Self>) {
        let (table, field, value) = match self.recs[to].kind.as_str() {
            "table" => (to, None, String::new()),
            "field" => (self.recs[to].parent, Some(to), String::new()),
            "option" => {
                let f = self.recs[self.recs[to].parent].refr;
                (self.recs[f].parent, Some(f), self.recs[to].text.clone())
            }
            _ => return,
        };
        let name = self.recs[table].text.clone();
        let Some(&id) = self.selected.get(&name.to_lowercase()) else {
            self.last = "pick a row first".into();
            return cx.notify();
        };
        match field {
            None => {
                self.delete(&name, id);
                self.let_go(&name, cx);
            }
            Some(f) => {
                let key = self.recs[f].text.clone();
                let value = if self.recs[to].kind == "option" { value } else {
                    let now = self.rows(&name).into_iter().find(|r| r.0 == id).and_then(|r| r.1.get(&key.to_lowercase()).cloned()).unwrap_or_default();
                    if yes(&now) { "no".into() } else { "yes".into() }
                };
                self.set(&name, id, &key, &value);
            }
        }
        cx.notify();
    }

    /// May this address be contacted? Anything not on this computer waits for the user.
    fn may(&self, url: &str) -> bool {
        match host_of(url) {
            Some((hp, local)) => (local || self.allowed.contains(&hp)) && !self.blocked.contains(&hp),
            None => false,
        }
    }

    /// Hosts some record wants to reach that the user has not yet decided about.
    fn waiting(&self) -> Vec<String> {
        let mut out: Vec<String> = vec![];
        for r in self.recs.iter().filter(|r| matches!(r.kind.as_str(), "api" | "picture")) {
            if let Some((hp, local)) = host_of(&r.text) {
                if !local && !self.allowed.contains(&hp) && !self.blocked.contains(&hp) && !out.contains(&hp) {
                    out.push(hp);
                }
            }
        }
        out
    }

    /// Ten times a second: take in what has come back, and ask again where an address is due.
    /// Whatever just happened is shown as a notification in the corner of the window.
    fn tell(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.last.is_empty() {
            return;
        }
        let what = std::mem::take(&mut self.last);
        window.push_notification(
            if what.starts_with("sending") { Notification::info(what) }
            else if what.starts_with("saved") || what.contains(" answered 2") { Notification::success(what) }
            else { Notification::error(what) },
            cx,
        );
    }

    fn tick(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.tell(window, cx);
        self.fill(window, cx);
        let now = format!("{:?}", self.loose(cx));          // a search box or filter changed: the lists are out of date
        if now != self.narrowed {
            self.narrowed = now;
            cx.notify();
        }
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                Msg::Json(url, got) => {
                    self.flying.remove(&url);
                    match got.map(|b| serde_json::from_slice::<serde_json::Value>(&b)) {
                        Ok(Ok(serde_json::Value::Array(a))) => { self.fetched.insert(url, a); }
                        Ok(Ok(v)) => { self.fetched.insert(url, vec![v]); }
                        Ok(Err(e)) => self.last = format!("{url}: not JSON ({e})"),
                        Err(e) => self.last = format!("{url}: {e}"),
                    }
                }
                Msg::Picture(url, got) => {
                    self.flying.remove(&url);
                    match got {
                        Ok(p) => {
                            if let Some(old) = self.pictures.insert(url, p) {
                                cx.drop_image(old, None);       // or every reload stays in the texture atlas
                            }
                        }
                        Err(e) => self.last = format!("{url}: {e}"),
                    }
                }
                Msg::Sent(what) => {
                    self.last = what;
                    self.asked.clear();                       // something changed over there: read everything again
                }
            }
            cx.notify();
        }
        let now = Instant::now();
        // the newest record may still be receiving its words: a half-written URL is not asked for
        let settled = if now.duration_since(self.changed) > Duration::from_secs(1) { self.recs.len() } else { self.recs.len().saturating_sub(1) };
        let wants: Vec<(String, bool, Option<u64>)> = self.recs[..settled].iter().filter_map(|r| match (r.kind.as_str(), r.variant) {
            ("api", 0) => Some((r.text.clone(), false, None)),
            ("api", 1) => Some((r.text.clone(), false, Some(2))),
            ("api", 2) => Some((r.text.clone(), false, Some(10))),
            ("picture", v) => Some((r.text.clone(), true, (v == 1).then_some(2))),
            _ => None,
        }).collect();
        for (url, picture, every) in wants {
            let due = match (self.asked.get(&url), every) {
                (None, _) => true,
                (Some(t), Some(s)) => now.duration_since(*t) >= Duration::from_secs(s),
                (Some(_), None) => false,
            };
            if !due || self.flying.contains(&url) || !self.may(&url) {
                continue;
            }
            self.asked.insert(url.clone(), now);
            self.flying.insert(url.clone());
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                let got = request(&url, None).and_then(|(code, b)| if code < 300 { Ok(b) } else { Err(format!("answered {code}")) });
                // a picture is decoded here, off the window's thread, so the new one can replace the old
                // in one frame (decoding in the window left a gap that collapsed the page and lost the scroll position)
                let msg = if picture {
                    let decoded = got.and_then(|b| {
                        let mut px = image::load_from_memory(&b).map_err(|e| e.to_string())?.into_rgba8();
                        px.pixels_mut().for_each(|p| p.0.swap(0, 2));      // the window wants BGRA
                        Ok(Arc::new(RenderImage::new(vec![image::Frame::new(px)])))
                    });
                    Msg::Picture(url, decoded)
                } else {
                    Msg::Json(url, got)
                };
                tx.send(msg).ok();
            });
        }
    }

    /// The app's own data file, if `data.dsn` names one and this table lives in it.
    fn source(&self, table: &str) -> Source {
        let Ok(dsn) = std::fs::read_to_string(format!("{}/data.dsn", self.path)) else { return Source::Store };
        let dsn = dsn.trim();
        let file = if dsn.starts_with('/') { dsn.to_string() } else { format!("{}/{}", self.path, dsn) };
        if file.to_lowercase().ends_with(".csv") {
            let stem = std::path::Path::new(&file).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            return if slug(&stem) == slug(table) { Source::Csv(file) } else { Source::Store };
        }
        match rusqlite::Connection::open(&file) {
            Ok(db) => Source::Sqlite(db),
            Err(_) => Source::Store,
        }
    }

    /// Every row of a table: (row id, lower-cased column name -> value as text).
    fn rows(&self, table: &str) -> Vec<Row> {
        let mut out: Vec<Row> = vec![];
        match self.source(table) {
            Source::Csv(file) => {
                let (head, lines) = read_csv(&file);
                let at = head.iter().position(|h| h.eq_ignore_ascii_case(ID));
                let mut top = at.map(|at| lines.iter().filter_map(|l| l[at].trim().parse::<i64>().ok()).max().unwrap_or(0)).unwrap_or(0);
                for (n, l) in lines.into_iter().enumerate() {
                    let id = match at {                       // no id column yet: rows are numbered as they stand, as keyed() will number them
                        None => n as i64 + 1,
                        Some(at) => l[at].trim().parse::<i64>().unwrap_or_else(|_| { top += 1; top }),
                    };
                    out.push((id, head.iter().map(|h| h.to_lowercase()).zip(l).filter(|(h, _)| h != ID).collect()));
                }
            }
            Source::Sqlite(db) => {
                let Some(t) = real_table(&db, table) else { return out };
                let cols = columns(&db, &t);
                let Ok(mut q) = db.prepare(&format!("SELECT rowid, * FROM {}", ident(&t))) else { return out };
                let found = q.query_map([], |r| {
                    let mut cells = HashMap::new();
                    for (n, (c, _)) in cols.iter().enumerate() {
                        let v = match r.get::<_, rusqlite::types::Value>(n + 1)? {
                            rusqlite::types::Value::Null | rusqlite::types::Value::Blob(_) => String::new(),
                            rusqlite::types::Value::Integer(i) => i.to_string(),
                            rusqlite::types::Value::Real(x) => number(x),
                            rusqlite::types::Value::Text(t) => t,
                        };
                        if !c.eq_ignore_ascii_case(ID) {
                            cells.insert(c.to_lowercase(), v);
                        }
                    }
                    Ok((r.get::<_, i64>(0)?, cells))
                });
                out.extend(found.into_iter().flatten().flatten());
            }
            Source::Store => {
                let Ok(mut q) = self.db.prepare(
                    "SELECT r.id, c.field, c.value FROM rows r LEFT JOIN cells c ON c.row = r.id WHERE r.tbl = ?1 ORDER BY r.id",
                ) else { return out };
                let found = q.query_map([table], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Option<String>>(1)?, r.get::<_, Option<String>>(2)?)));
                for (id, field, value) in found.into_iter().flatten().flatten() {
                    if out.last().map(|r| r.0) != Some(id) {
                        out.push((id, HashMap::new()));
                    }
                    if let (Some(f), Some(v)) = (field, value) {
                        out.last_mut().unwrap().1.insert(f.to_lowercase(), v);
                    }
                }
            }
        }
        out
    }

    /// Store a new row. -> whether it was stored
    fn insert(&self, table: &str, values: &[(String, String)]) -> bool {
        match self.source(table) {
            Source::Csv(file) => {
                let (mut head, mut lines) = read_csv(&file);
                let key = keyed(&mut head, &mut lines);
                let mut row = vec![String::new(); head.len()];
                row[key] = fresh(&lines, key).to_string();
                for (f, v) in values {
                    let at = head.iter().position(|h| h.to_lowercase() == f.to_lowercase()).unwrap_or_else(|| {
                        head.push(f.clone());                 // a field the file did not have yet: a new column
                        lines.iter_mut().for_each(|l| l.push(String::new()));
                        row.push(String::new());
                        head.len() - 1
                    });
                    row[at] = v.clone();
                }
                lines.push(row);
                write_csv(&file, &head, &lines)
            }
            Source::Sqlite(db) => {
                let t = real_table(&db, table).unwrap_or_else(|| table.to_string());
                let fields: Vec<String> = values.iter().map(|(f, _)| f.clone()).collect();
                prepare_table(&db, &t, &fields);
                let cols = columns(&db, &t);
                let pairs: Vec<(String, String)> = values.iter().filter_map(|(f, v)| {
                    let (c, decl) = cols.iter().find(|(c, _)| c.to_lowercase() == f.to_lowercase())?;
                    Some((c.clone(), sql_value(decl, v)))
                }).collect();
                let sql = format!("INSERT INTO {} ({}) VALUES ({})", ident(&t),
                    pairs.iter().map(|(c, _)| ident(c)).collect::<Vec<_>>().join(", "), vec!["?"; pairs.len()].join(", "));
                db.execute(&sql, rusqlite::params_from_iter(pairs.iter().map(|(_, v)| v))).is_ok()
            }
            Source::Store => {
                if self.db.execute("INSERT INTO rows(tbl) VALUES (?1)", [table]).is_err() {
                    return false;
                }
                let row = self.db.last_insert_rowid();
                values.iter().for_each(|(f, v)| self.set(table, row, f, v));
                true
            }
        }
    }

    fn set(&self, table: &str, row: i64, field: &str, value: &str) {
        match self.source(table) {
            Source::Csv(file) => {
                let (mut head, mut lines) = read_csv(&file);
                let key = keyed(&mut head, &mut lines);
                let want = row.to_string();
                if let (Some(at), Some(l)) = (head.iter().position(|h| h.to_lowercase() == field.to_lowercase()), lines.iter_mut().find(|l| l[key].trim() == want)) {
                    l[at] = value.to_string();
                    write_csv(&file, &head, &lines);
                }
            }
            Source::Sqlite(db) => {
                let Some(t) = real_table(&db, table) else { return };
                if let Some((c, decl)) = columns(&db, &t).into_iter().find(|(c, _)| c.to_lowercase() == field.to_lowercase()) {
                    db.execute(&format!("UPDATE {} SET {} = ?1 WHERE rowid = ?2", ident(&t), ident(&c)), rusqlite::params![sql_value(&decl, value), row]).ok();
                }
            }
            Source::Store => {
                self.db.execute("INSERT OR REPLACE INTO cells(row, field, value) VALUES (?1, ?2, ?3)", rusqlite::params![row, field, value]).ok();
            }
        }
    }

    fn delete(&self, table: &str, row: i64) {
        match self.source(table) {
            Source::Csv(file) => {
                let (mut head, mut lines) = read_csv(&file);
                let key = keyed(&mut head, &mut lines);
                let want = row.to_string();
                if let Some(n) = lines.iter().position(|l| l[key].trim() == want) {
                    lines.remove(n);
                    write_csv(&file, &head, &lines);
                }
            }
            Source::Sqlite(db) => {
                if let Some(t) = real_table(&db, table) {
                    db.execute(&format!("DELETE FROM {} WHERE rowid = ?1", ident(&t)), [row]).ok();
                }
            }
            Source::Store => {
                self.db.execute("DELETE FROM cells WHERE row = ?1", [row]).ok();
                self.db.execute("DELETE FROM rows WHERE id = ?1", [row]).ok();
            }
        }
    }

    /// The form above record `i`, if there is one.
    fn form_of(&self, mut i: usize) -> Option<usize> {
        while i != 0 {
            i = self.recs[i].parent;
            if self.recs[i].kind == "form" {
                return Some(i);
            }
        }
        None
    }

    /// The picked row of a table is let go: nothing is picked, and its lists no longer mark a row.
    fn let_go(&mut self, table: &str, cx: &mut Context<Self>) {
        let name = table.to_lowercase();
        self.selected.remove(&name);
        for g in self.grids.values().cloned().collect::<Vec<_>>() {
            if g.read(cx).delegate().table.to_lowercase() == name {
                g.update(cx, |g, cx| g.clear_selection(cx));
            }
        }
    }

    /// An editing form (variant 1) holds the row picked in a list of its table, and is blank when none
    /// is picked. Whenever the pick changes its controls are filled again.
    fn fill(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        for form in 1..self.recs.len() {
            let table = self.recs[form].refr;
            if self.recs[form].kind != "form" || self.recs[form].variant != 1 || table == 0 || table >= form || self.recs[table].kind != "table" {
                continue;
            }
            let id = self.selected.get(&self.recs[table].text.to_lowercase()).copied();
            if self.loaded.get(&form) == Some(&id) {
                continue;
            }
            let bound: Vec<usize> = (1..self.recs.len()).filter(|&c| self.recs[c].refr != 0 && self.form_of(c) == Some(form)).collect();
            let ready = bound.iter().all(|c| match self.recs[*c].kind.as_str() {
                "input" if self.recs[*c].variant == 5 => self.dates.contains_key(c),
                "input" | "textarea" => self.inputs.contains_key(c),
                "select" => self.selects.contains_key(c),
                _ => true,
            });
            if !ready || bound.is_empty() {
                continue;                                     // not drawn yet: the next tick fills it
            }
            let row = id.and_then(|id| self.rows_of(table).into_iter().find(|r| r.0 == id)).map(|r| r.1);
            for c in bound {
                let value = row.as_ref().and_then(|r| r.get(&self.recs[self.recs[c].refr].text.to_lowercase()).cloned());
                match self.recs[c].kind.as_str() {
                    "input" if self.recs[c].variant == 5 => {
                        let day = value.and_then(|v| v.trim().parse::<jiff::civil::Date>().ok());
                        let s = self.dates[&c].clone();
                        s.update(cx, |s, cx| s.set_date(Date::Single(day), window, cx));
                    }
                    "input" | "textarea" => {
                        let s = self.inputs[&c].clone();
                        s.update(cx, |s, cx| s.set_value(value.unwrap_or_default(), window, cx));
                    }
                    "select" => {
                        let (opts, s) = self.selects[&c].clone();
                        let at = value.and_then(|v| opts.iter().position(|o| o.to_lowercase() == v.to_lowercase())).unwrap_or(0);
                        if !opts.is_empty() {
                            s.update(cx, |s, cx| s.set_selected_index(Some(IndexPath::default().row(at)), window, cx));
                        }
                    }
                    "checkbox" => {
                        let on = value.map(|v| yes(&v)).unwrap_or(self.recs[c].variant == 1);
                        self.checks.insert(c, on);
                    }
                    _ => {}
                }
            }
            self.loaded.insert(form, id);
            cx.notify();
        }
    }

    /// A save button was pressed: store what the form's bound controls hold as a new row, then empty them.
    /// An editing form with a row picked writes to that row; the pick is then let go and the form is blank.
    fn save(&mut self, form: usize, window: &mut Window, cx: &mut Context<Self>) {
        let table = self.recs[form].refr;
        if table == 0 || table >= self.recs.len() {
            return;
        }
        let bound: Vec<usize> = (1..self.recs.len()).filter(|&c| self.recs[c].refr != 0 && self.form_of(c) == Some(form)).collect();
        let mut values = vec![];
        for &c in &bound {
            let field = self.recs[self.recs[c].refr].text.clone();
            let value = match self.recs[c].kind.as_str() {
                "input" if self.recs[c].variant == 5 => self.dates.get(&c).and_then(|s| s.read(cx).date().format("%Y-%m-%d")).map(|d| d.to_string()).unwrap_or_default(),
                "input" | "textarea" => self.inputs.get(&c).map(|s| s.read(cx).value().to_string()).unwrap_or_default(),
                "select" => self.selects.get(&c).and_then(|s| s.1.read(cx).selected_value().map(|v| v.to_string())).unwrap_or_default(),
                "checkbox" => if self.checks.get(&c).copied().unwrap_or(false) { "yes".into() } else { "no".into() },
                _ => continue,
            };
            values.push((c, field, value));
        }
        if self.recs[table].kind == "api" {
            // the form sends: its values go to the address as one JSON object, typed by the fields
            let url = self.recs[table].text.clone();
            if !self.may(&url) {
                self.last = format!("{url}: not allowed");
                return cx.notify();
            }
            let mut body = serde_json::Map::new();
            for (c, field, value) in &values {
                let v = value.trim();
                let json = match self.recs[self.recs[*c].refr].variant {
                    1 => match v.parse::<f64>() { Ok(x) => serde_json::json!(x), Err(_) => continue },
                    3 => serde_json::json!(v == "yes"),
                    _ if v.is_empty() => continue,
                    _ => serde_json::json!(v),
                };
                body.insert(field.clone(), json);
            }
            let (tx, body) = (self.tx.clone(), serde_json::Value::Object(body).to_string());
            self.last = format!("sending to {url} ...");
            std::thread::spawn(move || {
                let said = match request(&url, Some(body)) {
                    Ok((code, b)) => format!("{url} answered {code}: {}", String::from_utf8_lossy(&b).chars().take(90).collect::<String>()),
                    Err(e) => format!("{url}: {e}"),
                };
                tx.send(Msg::Sent(said)).ok();
            });
            return cx.notify();
        }
        if !values.iter().any(|(c, _, v)| !v.trim().is_empty() && !matches!(self.recs[*c].kind.as_str(), "select" | "checkbox")) {
            return;                                           // nothing typed: not a row
        }
        let row: Vec<(String, String)> = values.iter().map(|(_, f, v)| (f.clone(), v.trim().to_string())).collect();
        let name = self.recs[table].text.clone();
        if let (1, Some(&id)) = (self.recs[form].variant, self.selected.get(&name.to_lowercase())) {
            row.iter().for_each(|(f, v)| self.set(&name, id, f, v));
            self.let_go(&name, cx);                           // the next tick empties the form
            self.last = format!("updated in {name}");
            if let Some(page) = self.target(&self.recs[form].text) {
                return self.go(page, cx);
            }
            return cx.notify();
        }
        if !self.insert(&self.recs[table].text.clone(), &row) {
            self.last = format!("could not save to {}", self.recs[table].text);
            return cx.notify();
        }
        for (c, _, _) in values {
            if let Some(s) = self.inputs.get(&c).cloned() {
                s.update(cx, |s, cx| s.set_value("", window, cx));
            }
            if let Some(s) = self.dates.get(&c).cloned() {
                s.update(cx, |s, cx| s.set_date(Date::Single(None), window, cx));
            }
            if self.recs[c].kind == "checkbox" {
                self.checks.insert(c, self.recs[c].variant == 1);
            }
        }
        self.last = format!("saved to {}", self.recs[table].text);
        if let Some(page) = self.target(&self.recs[form].text) {
            return self.go(page, cx);                         // a form whose words name a page opens it once the row is stored
        }
        cx.notify();
    }

    fn kids(&mut self, i: usize, window: &mut Window, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let ids: Vec<usize> = (1..self.recs.len())
            .filter(|&c| self.recs[c].parent == i && !matches!(self.recs[c].kind.as_str(), "table" | "field" | "option" | "api"))
            .collect();
        ids.into_iter().map(|c| self.node(c, window, cx)).collect()
    }

    fn node(&mut self, i: usize, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let r = self.recs[i].clone();
        let t = SharedString::from(if r.refr != 0 && matches!(r.kind.as_str(), "heading" | "text") { self.bound(r.refr) } else { r.text.clone() });
        let v = r.variant;
        match r.kind.as_str() {
            "page" => div()
                .flex().justify_center().w_full()
                .child(div().flex().flex_col().gap_6().p_6().w_full().max_w(px(768.)).children(self.kids(i, window, cx)))
                .into_any_element(),
            "nav" => div()
                .flex().items_center().gap_6().px_4().py_3().rounded_lg()
                .bg(rgb(if v == 1 { INK } else { 0xffffff }))
                .text_color(rgb(if v == 1 { 0xffffff } else { INK }))
                .border_1().border_color(rgb(BORDER))
                .child(div().font_weight(FontWeight::SEMIBOLD).child(t))
                .children(self.kids(i, window, cx))
                .into_any_element(),
            "stack" => {
                let d = div().flex().flex_col();
                let d = match v { 0 => d.gap_2(), 1 => d.gap_4(), _ => d.gap_8() };
                d.children(self.kids(i, window, cx)).into_any_element()
            }
            "row" => {
                let d = div().flex().flex_wrap().items_center().gap_3();
                let d = match v { 0 => d.justify_start(), 1 => d.justify_between(), _ => d.justify_end() };
                d.children(self.kids(i, window, cx)).into_any_element()
            }
            "grid" => {
                let d = div().grid().gap_4();
                let d = match v { 0 => d.grid_cols(1), 1 => d.grid_cols(2), 2 => d.grid_cols(3), _ => d.grid_cols(4) };
                d.children(self.kids(i, window, cx)).into_any_element()
            }
            "card" => {
                let d = div().flex().flex_col().gap_4().p_6().rounded_xl().bg(rgb(0xffffff)).border_1().border_color(rgb(BORDER));
                let d = if v == 1 { d.shadow_lg() } else { d };
                d.children(self.kids(i, window, cx)).into_any_element()
            }
            "form" | "list" => div().flex().flex_col().gap_4().children(self.kids(i, window, cx)).into_any_element(),
            "heading" => {
                let d = div().text_color(rgb(INK));
                let d = match v {
                    0 => d.text_3xl().font_weight(FontWeight::BOLD),
                    1 => d.text_xl().font_weight(FontWeight::SEMIBOLD),
                    _ => d.font_weight(FontWeight::SEMIBOLD),
                };
                d.child(t).into_any_element()
            }
            "text" => {
                let d = div().text_color(rgb(if v == 0 { 0x334155 } else { MUTED }));
                let d = if v == 2 { d.text_sm() } else { d };
                d.child(t).into_any_element()
            }
            "button" => {
                let b = Button::new(("record", i)).label(t);
                let b = match v % 4 { 0 => b.primary(), 2 => b.danger(), 3 => b.ghost(), _ => b };
                let b = if v >= 4 { b.large() } else { b };
                let to = r.refr;
                let editing = self.form_of(i).filter(|&f| self.recs[f].variant == 1 && self.recs[f].refr != 0);
                let b = match self.target(&r.text) {             // a button named after a page of this app opens it
                    _ if to != 0 => b.on_click(cx.listener(move |this, _, _, cx| this.act(to, cx))),
                    None if editing.is_some() => {               // a plain button in an editing form lets the row go: the form is blank again
                        let f = editing.unwrap();
                        b.on_click(cx.listener(move |this, _, _, cx| {
                            let name = this.recs[this.recs[f].refr].text.clone();
                            this.let_go(&name, cx);
                            this.loaded.remove(&f);
                            cx.notify();
                        }))
                    }
                    Some(page) => b.on_click(cx.listener(move |this, _, _, cx| this.go(page.clone(), cx))),
                    None => b,
                };
                div().flex().child(b).into_any_element()          // its own width, not the container's
            }
            "input" if v == 5 => {
                let state = self.dates.entry(i).or_insert_with(|| cx.new(|cx| DatePickerState::new(window, cx).date_format("%Y-%m-%d"))).clone();
                div().flex().flex_col().gap_1()
                    .child(Label::new(t))
                    .child(DatePicker::new(&state).placeholder("Pick a date").cleanable(true))
                    .into_any_element()
            }
            "input" | "textarea" => {
                let state = self
                    .inputs
                    .entry(i)
                    .or_insert_with(|| cx.new(|cx| InputState::new(window, cx)))
                    .clone();
                div().flex().flex_col().gap_1()
                    .child(Label::new(t))
                    .child(Input::new(&state))
                    .into_any_element()
            }
            "select" => {
                // its options are the records under it; they arrive one at a time, so the
                // dropdown is rebuilt whenever the list has grown
                let mut opts: Vec<SharedString> = (1..self.recs.len())
                    .filter(|&c| self.recs[c].parent == i)
                    .map(|c| SharedString::from(self.recs[c].text.clone()))
                    .collect();
                if r.refr != 0 && self.form_of(i).is_none() {
                    opts.insert(0, "All".into());              // outside a form it narrows a list: the first choice is no narrowing
                }
                if self.selects.get(&i).map(|(o, _)| o != &opts).unwrap_or(true) {
                    let first = if opts.is_empty() { None } else { Some(IndexPath::default()) };
                    let state = cx.new(|cx| SelectState::new(opts.clone(), first, window, cx));
                    self.selects.insert(i, (opts, state));
                }
                let state = self.selects[&i].1.clone();
                div().flex().flex_col().gap_1()
                    .child(Label::new(t))
                    .child(Select::new(&state))
                    .into_any_element()
            }
            "checkbox" => {
                let on = *self.checks.entry(i).or_insert(v == 1);
                Checkbox::new(("record", i)).label(t).checked(on)
                    .on_change(cx.listener(move |this, on: &bool, _, cx| {
                        this.checks.insert(i, *on);
                        cx.notify();
                    }))
                    .into_any_element()
            }
            "save" => {
                let form = r.refr;
                let b = Button::new(("record", i)).label(t).on_click(cx.listener(move |this, _, window, cx| this.save(form, window, cx)));
                div().flex().child(if v == 0 { b.primary() } else { b }).into_any_element()
            }
            "stat" => {
                // count of a table, sum / average of a number field, or the newest value of a field
                let (table, field) = if v == 0 { (r.refr, None) } else { (self.recs[r.refr].parent, Some(self.recs[r.refr].text.clone())) };
                let rows = self.rows_of(table);
                let figure = match field {
                    None => number(rows.len() as f64),
                    Some(f) if v == 3 => rows.last().and_then(|r| r.1.get(&f.to_lowercase()).cloned()).filter(|s| !s.is_empty()).unwrap_or_else(|| "-".into()),
                    Some(f) => {
                        let xs: Vec<f64> = rows.iter().filter_map(|r| r.1.get(&f.to_lowercase())?.replace(',', "").parse().ok()).collect();
                        let sum: f64 = xs.iter().sum::<f64>() + 0.0;      // an empty sum is -0 in Rust
                        number(if v == 1 || xs.is_empty() { sum } else { sum / xs.len() as f64 })
                    }
                };
                div().flex().flex_col().gap_1()
                    .child(div().text_sm().text_color(rgb(MUTED)).child(t))
                    .child(div().text_3xl().font_weight(FontWeight::BOLD).text_color(rgb(INK)).child(figure))
                    .into_any_element()
            }
            "picture" => match self.pictures.get(&r.text) {
                Some(p) => img(p.clone()).w_full().rounded_lg().into_any_element(),
                None => div().flex().items_center().justify_center().h_40().rounded_lg().bg(rgb(0xe2e8f0)).text_sm().text_color(rgb(MUTED))
                    .child(t).into_any_element(),
            },
            "rows" => {
                let table = r.refr;
                let mut fields: Vec<(String, usize)> = (1..self.recs.len())
                    .filter(|&c| self.recs[c].parent == table && self.recs[c].kind == "field")
                    .map(|c| (self.recs[c].text.clone(), self.recs[c].variant))
                    .collect();
                let rows = self.shown(table, cx);
                let (pick, v) = (v >= 2, if v >= 2 { if v == 3 { fields.truncate(3); } 0 } else { v });
                let live = self.recs[table].kind == "table";  // what an address returned is shown, not edited
                let v = if live { v } else { 0 };
                let name = self.recs[table].text.clone();
                // a list inside a grid of columns has only its share of the page's width
                let (mut width, mut up) = (640f32, r.parent);
                while up != 0 {
                    if self.recs[up].kind == "grid" {
                        let n = self.recs[up].variant as f32 + 1.;
                        width = (width - 16. * (n - 1.)) / n - 30.;
                    }
                    up = self.recs[up].parent;
                }
                let page = cx.weak_entity();
                if !self.grids.contains_key(&i) {
                    let state = cx.new(|cx| TableState::new(Grid { page, rec: i, table: name.clone(), fields: vec![], raw: vec![], rows: vec![], live, delete: v == 1, sort: None, width }, window, cx)
                        .col_movable(false).row_selectable(pick).col_selectable(false));
                    if pick {
                        // clicking a row picks it: bound headings, text and buttons are then about that row
                        cx.subscribe(&state, |this, state, ev: &TableEvent, cx| {
                            if let TableEvent::SelectRow(ix) = ev {
                                let g = state.read(cx).delegate();
                                let (rec, table) = (g.rec, g.table.to_lowercase());
                                if let Some(id) = g.rows.get(*ix).map(|r| r.0) {
                                    this.selected.insert(table, id);
                                    // a list whose words name a page opens that page about the picked row
                                    match this.recs.get(rec).and_then(|r| this.target(&r.text)) {
                                        Some(page) => this.carry(page, cx),
                                        None => cx.notify(),
                                    }
                                }
                            }
                        }).detach();
                    }
                    self.grids.insert(i, state);
                }
                let state = self.grids[&i].clone();
                state.update(cx, |s, cx| {
                    let g = s.delegate_mut();
                    if g.fields != fields || g.raw != rows || g.live != live || g.delete != (v == 1) || g.table != name {
                        (g.fields, g.raw, g.live, g.delete, g.table) = (fields, rows.clone(), live, v == 1, name);
                        g.order();
                        s.refresh(cx);
                    }
                });
                if rows.is_empty() {
                    div().py_3().text_sm().text_color(rgb(MUTED)).child("No rows yet.").into_any_element()
                } else {
                    // the table scrolls inside its own box once it is taller than this
                    div().w_full().h(px((rows.len().min(12) as f32 + 1.) * 34. + 14.)).child(DataTable::new(&state).bordered(false)).into_any_element()
                }
            }
            "link" => {
                let d = div().id(("link", i)).text_sm().font_weight(FontWeight::MEDIUM).text_color(rgb(if v == 0 { 0x4f46e5 } else { MUTED })).child(t);
                match self.target(&r.text) {                  // a link named after a page of this app opens it
                    Some(page) => d.cursor_pointer().on_click(cx.listener(move |this, _, _, cx| this.go(page.clone(), cx))).into_any_element(),
                    None => d.into_any_element(),
                }
            }
            "badge" => match v { 1 => Tag::success(), 2 => Tag::warning(), 3 => Tag::danger(), _ => Tag::secondary() }.child(t).into_any_element(),
            "item" => div().py_2().text_sm().text_color(rgb(0x334155)).border_b_1().border_color(rgb(0xe2e8f0)).child(t).into_any_element(),
            "image" => div().flex().items_center().justify_center().h_40().rounded_lg().bg(rgb(0xe2e8f0)).text_sm().text_color(rgb(MUTED)).child(t).into_any_element(),
            "divider" => Separator::horizontal().into_any_element(),
            "alert" => match v {
                1 => Alert::success(("record", i), t),
                2 => Alert::warning(("record", i), t),
                3 => Alert::error(("record", i), t),
                _ => Alert::info(("record", i), t),
            }
            .into_any_element(),
            "avatar" => Avatar::new().name(t).into_any_element(),
            _ => div().child(t).into_any_element(),
        }
    }
}

impl Render for Page {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let body = if self.recs.is_empty() {
            div().p_6().text_color(rgb(MUTED)).child("waiting for records...").into_any_element()
        } else {
            self.node(0, window, cx)
        };
        // the title bar gives the window its close / maximise buttons and a place to drag it by
        div().size_full().flex().flex_col().bg(rgb(0xf8fafc))
            // a family with separate bold files: the desktop's default (Ubuntu) is one variable
            // font, and GPUI drew every weight of it as regular
            .font_family(std::env::var("RECORDS_FONT").unwrap_or_else(|_| "Noto Sans".into()))
            .child(TitleBar::new().child(
                div().flex().items_center().gap_2().text_sm()
                    .child(div().font_weight(FontWeight::SEMIBOLD).child(if self.pages.is_empty() { String::new() } else { self.current.clone() }))
                    .child(div().text_color(rgb(MUTED)).child(format!("{} records", self.recs.len()))),
            ))
            .children(self.waiting().into_iter().map(|host| {
                let (yes, no) = (host.clone(), host.clone());
                div().flex().items_center().gap_3().px_4().py_2().bg(rgb(0xfef3c7)).text_sm()
                    .child(div().flex_1().child(format!("This tool wants to contact {host}. Nothing has been sent to it.")))
                    .child(Button::new(SharedString::from(format!("allow-{host}"))).primary().label("Allow")
                        .on_click(cx.listener(move |this, _, _, cx| { this.allowed.insert(yes.clone()); cx.notify(); })))
                    .child(Button::new(SharedString::from(format!("block-{host}"))).label("Block")
                        .on_click(cx.listener(move |this, _, _, cx| { this.blocked.insert(no.clone()); cx.notify(); })))
            }))
            .child(
                div().flex().flex_1().min_h_0()
                    // an app's pages are listed down the side
                    .children((!self.pages.is_empty()).then(|| {
                        let app = std::path::Path::new(&self.path).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                        Sidebar::new("pages")
                            .header(div().px_2().py_1().text_sm().font_weight(FontWeight::SEMIBOLD).child(app))
                            .child(SidebarMenu::new().children(self.pages.clone().into_iter().map(|p| {
                                SidebarMenuItem::new(p.clone()).active(p == self.current)
                                    .on_click(cx.listener(move |this, _, _, cx| this.go(p.clone(), cx)))
                            })))
                    }))
                    .child(div().id("page").flex_1().h_full().overflow_y_scrollbar().child(body)),
            )
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--lint") {      // check an app's records and say what the viewer would not do
        std::process::exit(lint::run(&args[1..]));
    }
    let path = std::env::args().nth(1).unwrap_or_else(|| "/dev/shm/ui_records.txt".to_string());
    application().with_assets(assets::Assets).run(move |cx| {
        init(cx);
        open_window(TitleBar::window_options(), cx, |window, cx| {
            cx.new(|cx| {
                cx.spawn_in(window, async move |this, cx| {
                    loop {
                        cx.background_executor().timer(Duration::from_millis(100)).await;
                        let alive = this.update_in(cx, |page: &mut Page, window, cx| {
                            let pages = if std::path::Path::new(&page.path).is_dir() { page.list_pages() } else { vec![] };
                            if pages != page.pages {
                                if !pages.is_empty() && !pages.contains(&page.current) {
                                    page.current = pages[0].clone();
                                }
                                page.pages = pages;
                                cx.notify();
                            }
                            let now = load(&page.file());
                            if now != page.recs {
                                if now.len() < page.recs.len() {
                                    page.inputs.clear();
                                    page.selects.clear();
                                    page.checks.clear();
                                    page.dates.clear();
                                    page.grids.clear();
                                }
                                page.recs = now;
                                page.changed = Instant::now();
                                cx.notify();
                            }
                            page.tick(window, cx);
                        });
                        if alive.is_err() {
                            break;
                        }
                    }
                })
                .detach();
                let (tx, rx) = mpsc::channel();
                Page { path, pages: vec![], current: std::env::args().nth(2).unwrap_or_else(|| "main".into()), recs: vec![], inputs: HashMap::new(), selects: HashMap::new(), checks: HashMap::new(), dates: HashMap::new(), grids: HashMap::new(), selected: HashMap::new(), loaded: HashMap::new(), narrowed: String::new(), db: open_db(),
                       fetched: HashMap::new(), pictures: HashMap::new(), asked: HashMap::new(), flying: HashSet::new(),
                       allowed: HashSet::new(), blocked: HashSet::new(), last: String::new(), changed: Instant::now(), tx, rx }
            })
        })
        .expect("Failed to open window");
    });
}
