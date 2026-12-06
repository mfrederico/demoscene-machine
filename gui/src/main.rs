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
//!     cargo run --release -- /dev/shm/ui_records.txt
//!
//! Rows are stored by table name in ~/.local/share/records-view/data.db (or $RECORDS_DB).

use gpui_kit::component::{
    alert::Alert,
    avatar::Avatar,
    button::{Button, ButtonVariants},
    checkbox::Checkbox,
    input::{Input, InputState},
    label::Label,
    scroll::ScrollableElement,
    select::{Select, SelectState},
    separator::Separator,
    tag::Tag,
};
use gpui_kit::component::{IndexPath, TitleBar};
use gpui_kit::*;
use std::{collections::HashMap, time::Duration};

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
    recs: Vec<Rec>,
    inputs: HashMap<usize, Entity<InputState>>,
    selects: HashMap<usize, (Vec<SharedString>, Entity<SelectState<Vec<SharedString>>>)>,
    checks: HashMap<usize, bool>,
    db: rusqlite::Connection,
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
        "CREATE TABLE IF NOT EXISTS rows(id INTEGER PRIMARY KEY, tbl TEXT NOT NULL);
         CREATE TABLE IF NOT EXISTS cells(row INTEGER NOT NULL, field TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY(row, field));",
    )
    .expect("prepare the data file");
    db
}

fn number(x: f64) -> String {
    if x.fract() == 0.0 { format!("{x:.0}") } else { format!("{x:.2}") }
}

const BORDER: u32 = 0xcbd5e1;
const MUTED: u32 = 0x64748b;
const INK: u32 = 0x0f172a;

impl Page {
    fn rows(&self, table: &str) -> Vec<Row> {
        let mut out: Vec<Row> = vec![];
        let Ok(mut q) = self.db.prepare(
            "SELECT r.id, c.field, c.value FROM rows r LEFT JOIN cells c ON c.row = r.id WHERE r.tbl = ?1 ORDER BY r.id",
        ) else { return out };
        let found = q.query_map([table], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Option<String>>(1)?, r.get::<_, Option<String>>(2)?)));
        for (id, field, value) in found.into_iter().flatten().flatten() {
            if out.last().map(|r| r.0) != Some(id) {
                out.push((id, HashMap::new()));
            }
            if let (Some(f), Some(v)) = (field, value) {
                out.last_mut().unwrap().1.insert(f, v);
            }
        }
        out
    }

    fn set(&self, row: i64, field: &str, value: &str) {
        self.db.execute("INSERT OR REPLACE INTO cells(row, field, value) VALUES (?1, ?2, ?3)", rusqlite::params![row, field, value]).ok();
    }

    fn delete(&self, row: i64) {
        self.db.execute("DELETE FROM cells WHERE row = ?1", [row]).ok();
        self.db.execute("DELETE FROM rows WHERE id = ?1", [row]).ok();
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

    /// A save button was pressed: store what the form's bound controls hold as a new row, then empty them.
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
                "input" | "textarea" => self.inputs.get(&c).map(|s| s.read(cx).value().to_string()).unwrap_or_default(),
                "select" => self.selects.get(&c).and_then(|s| s.1.read(cx).selected_value().map(|v| v.to_string())).unwrap_or_default(),
                "checkbox" => if self.checks.get(&c).copied().unwrap_or(false) { "yes".into() } else { "no".into() },
                _ => continue,
            };
            values.push((c, field, value));
        }
        if !values.iter().any(|(c, _, v)| !v.trim().is_empty() && !matches!(self.recs[*c].kind.as_str(), "select" | "checkbox")) {
            return;                                           // nothing typed: not a row
        }
        if self.db.execute("INSERT INTO rows(tbl) VALUES (?1)", [&self.recs[table].text]).is_err() {
            return;
        }
        let row = self.db.last_insert_rowid();
        for (c, field, value) in values {
            self.set(row, &field, value.trim());
            if let Some(s) = self.inputs.get(&c).cloned() {
                s.update(cx, |s, cx| s.set_value("", window, cx));
            }
            if self.recs[c].kind == "checkbox" {
                self.checks.insert(c, self.recs[c].variant == 1);
            }
        }
        cx.notify();
    }

    fn kids(&mut self, i: usize, window: &mut Window, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let ids: Vec<usize> = (1..self.recs.len())
            .filter(|&c| self.recs[c].parent == i && !matches!(self.recs[c].kind.as_str(), "table" | "field" | "option"))
            .collect();
        ids.into_iter().map(|c| self.node(c, window, cx)).collect()
    }

    fn node(&mut self, i: usize, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let r = self.recs[i].clone();
        let t = SharedString::from(r.text.clone());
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
                let b = match v { 0 => b.primary(), 2 => b.danger(), 3 => b.ghost(), _ => b };
                div().flex().child(b).into_any_element()          // its own width, not the container's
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
                let opts: Vec<SharedString> = (1..self.recs.len())
                    .filter(|&c| self.recs[c].parent == i)
                    .map(|c| SharedString::from(self.recs[c].text.clone()))
                    .collect();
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
                // count of a table, or sum / average of a number field
                let (table, field) = if v == 0 { (r.refr, None) } else { (self.recs[r.refr].parent, Some(self.recs[r.refr].text.clone())) };
                let rows = self.rows(&self.recs[table].text);
                let figure = match field {
                    None => rows.len() as f64,
                    Some(f) => {
                        let xs: Vec<f64> = rows.iter().filter_map(|r| r.1.get(&f)?.replace(',', "").parse().ok()).collect();
                        let sum: f64 = xs.iter().sum();
                        if v == 1 || xs.is_empty() { sum } else { sum / xs.len() as f64 }
                    }
                };
                div().flex().flex_col().gap_1()
                    .child(div().text_sm().text_color(rgb(MUTED)).child(t))
                    .child(div().text_3xl().font_weight(FontWeight::BOLD).text_color(rgb(INK)).child(number(figure)))
                    .into_any_element()
            }
            "rows" => {
                let table = r.refr;
                let fields: Vec<(String, usize)> = (1..self.recs.len())
                    .filter(|&c| self.recs[c].parent == table && self.recs[c].kind == "field")
                    .map(|c| (self.recs[c].text.clone(), self.recs[c].variant))
                    .collect();
                let rows = self.rows(&self.recs[table].text);
                let line = || div().flex().items_center().gap_3().py_2().border_b_1().border_color(rgb(0xe2e8f0));
                let mut list = div().flex().flex_col().text_sm().child(
                    line().font_weight(FontWeight::SEMIBOLD).text_color(rgb(MUTED))
                        .children(fields.iter().map(|(f, _)| div().flex_1().child(f.clone())))
                        .children((v == 1).then(|| div().w_20())),
                );
                if rows.is_empty() {
                    list = list.child(div().py_3().text_color(rgb(MUTED)).child("No rows yet."));
                }
                for (id, cells) in rows {
                    let mut l = line().text_color(rgb(0x334155));
                    for (f, ftype) in &fields {
                        let value = cells.get(f).cloned().unwrap_or_default();
                        l = l.child(if *ftype == 3 {
                            // a yes/no field is a live tick box: ticking it changes the stored row
                            let f = f.clone();
                            div().flex_1().child(
                                Checkbox::new(SharedString::from(format!("tick-{i}-{id}-{f}"))).checked(value == "yes")
                                    .on_change(cx.listener(move |this, on: &bool, _, cx| {
                                        this.set(id, &f, if *on { "yes" } else { "no" });
                                        cx.notify();
                                    })),
                            )
                        } else {
                            div().flex_1().child(value)
                        });
                    }
                    if v == 1 {
                        l = l.child(div().w_20().flex().justify_end().child(
                            Button::new(SharedString::from(format!("delete-{i}-{id}"))).ghost().label("Delete")
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.delete(id);
                                    cx.notify();
                                })),
                        ));
                    }
                    list = list.child(l);
                }
                list.into_any_element()
            }
            "link" => div().text_sm().font_weight(FontWeight::MEDIUM).text_color(rgb(if v == 0 { 0x4f46e5 } else { MUTED })).child(t).into_any_element(),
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
            .child(TitleBar::new().child(div().text_sm().child(format!("UI records: {}", self.recs.len()))))
            .child(div().id("page").flex_1().overflow_y_scrollbar().child(body))
    }
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "/dev/shm/ui_records.txt".to_string());
    application().with_assets(assets::Assets).run(move |cx| {
        init(cx);
        open_window(TitleBar::window_options(), cx, |_, cx| {
            cx.new(|cx| {
                cx.spawn(async move |this, cx| {
                    loop {
                        cx.background_executor().timer(Duration::from_millis(100)).await;
                        let alive = this.update(cx, |page: &mut Page, cx| {
                            let now = load(&page.path);
                            if now != page.recs {
                                if now.len() < page.recs.len() {
                                    page.inputs.clear();
                                    page.selects.clear();
                                    page.checks.clear();
                                }
                                page.recs = now;
                                cx.notify();
                            }
                        });
                        if alive.is_err() {
                            break;
                        }
                    }
                })
                .detach();
                Page { path, recs: vec![], inputs: HashMap::new(), selects: HashMap::new(), checks: HashMap::new(), db: open_db() }
            })
        })
        .expect("Failed to open window");
    });
}
