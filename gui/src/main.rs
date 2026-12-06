//! A native window that draws UI records as they arrive.
//!
//! The model's write head fires one record per component (kind, parent, variant) and the CPU
//! validates each one (ui/uilib.py). Accepted records are appended to a stream file, one per line:
//!
//!     kind <tab> parent <tab> variant <tab> words
//!
//! This program watches that file and rebuilds the page from it, so the window fills in while the
//! model is still working. It is a second expander for the same records that ui/uilib.py turns
//! into HTML.
//!
//!     cargo run --release -- /dev/shm/ui_records.txt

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
    text: String,
}

fn load(path: &str) -> Vec<Rec> {
    let Ok(s) = std::fs::read_to_string(path) else { return vec![] };
    s.lines()
        .filter_map(|l| {
            let mut f = l.splitn(4, '\t');
            Some(Rec {
                kind: f.next()?.to_string(),
                parent: f.next()?.parse().ok()?,
                variant: f.next()?.parse().ok()?,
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
}

const BORDER: u32 = 0xcbd5e1;
const MUTED: u32 = 0x64748b;
const INK: u32 = 0x0f172a;

impl Page {
    fn kids(&mut self, i: usize, window: &mut Window, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let ids: Vec<usize> = (1..self.recs.len()).filter(|&c| self.recs[c].parent == i).collect();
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
            "option" => div().into_any_element(),
            "checkbox" => Checkbox::new(("record", i)).label(t).checked(v == 1).into_any_element(),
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
                Page { path, recs: vec![], inputs: HashMap::new(), selects: HashMap::new() }
            })
        })
        .expect("Failed to open window");
    });
}
