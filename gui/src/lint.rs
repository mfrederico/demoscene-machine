//! A linter for an app's records, built on what the viewer in this crate does with them.
//!
//!     records-view --lint apps/myapp            every page of the app
//!     records-view --lint apps/myapp main       one page
//!
//! The checker the model talks to (ui/applib.py) says whether a record is well formed: is there such
//! a parent, can a card hold this, does the field's type fit the control. It cannot say whether the
//! page then does anything. This can, because it reads the records the way the viewer reads them:
//! a button the viewer would give no handler, a detail heading on a page where no row can ever be
//! picked, a search box that narrows a list which is not there, a form whose values nothing stores.
//!
//! One finding per line, `page:record: error|warning: what`. An error is something the viewer will
//! not do; a warning is something that is probably not meant. Exit status 1 if there is an error.

use crate::{ID, Rec, load, read_csv, slug};
use std::collections::HashMap;

pub struct Finding {
    pub page: String,
    pub rec: usize,
    pub error: bool,
    pub what: String,
}

fn pages_of(dir: &str) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(dir).into_iter().flatten().flatten()
        .filter_map(|e| e.file_name().to_string_lossy().strip_suffix(".records").map(str::to_string))
        .collect();
    out.sort_by_key(|n| (n != "main", n.clone()));
    out
}

/// The form a record sits in, as the viewer finds it.
fn form_of(r: &[Rec], mut i: usize) -> Option<usize> {
    while i != 0 {
        i = r[i].parent;
        if r[i].kind == "form" {
            return Some(i);
        }
    }
    None
}

/// The table (by name, lower case) a record acts on through its ref: a table, a field of one, or an
/// option of a dropdown bound to a field.
fn table_of(r: &[Rec], to: usize) -> Option<String> {
    let t = match r.get(to)?.kind.as_str() {
        "table" => to,
        "field" => r[to].parent,
        "option" => {
            let f = r.get(r[to].parent)?.refr;
            if f == 0 { return None }
            r.get(f)?.parent
        }
        _ => return None,
    };
    (r.get(t)?.kind == "table").then(|| r[t].text.to_lowercase())
}

/// The tables of which a row can be picked on this page: a list of variant 2 or 3 that stays here.
fn pickable(r: &[Rec], pages: &[String]) -> Vec<String> {
    r.iter().filter(|x| x.kind == "rows" && (x.variant == 2 || x.variant == 3) && !pages.iter().any(|p| slug(p) == slug(&x.text)))
        .filter_map(|x| table_of(r, x.refr)).collect()
}

pub fn lint(dir: &str, only: Option<&str>) -> Vec<Finding> {
    let pages = pages_of(dir);
    let all: HashMap<String, Vec<Rec>> = pages.iter().map(|p| (p.clone(), load(&format!("{dir}/{p}.records")))).collect();
    // tables whose picked row is carried into a page: a list on another page that opens it
    let mut carried: HashMap<String, Vec<String>> = HashMap::new();
    for (from, r) in &all {
        for x in r.iter().filter(|x| x.kind == "rows" && (x.variant == 2 || x.variant == 3)) {
            if let (Some(to), Some(t)) = (pages.iter().find(|p| slug(p) == slug(&x.text) && *p != from), table_of(r, x.refr)) {
                carried.entry(to.clone()).or_default().push(t);
            }
        }
    }
    // the columns the data file has, if the app's rows live in a CSV
    let dsn = std::fs::read_to_string(format!("{dir}/data.dsn")).unwrap_or_default();
    let dsn = dsn.trim();
    let csv = dsn.to_lowercase().ends_with(".csv").then(|| {
        let file = if dsn.starts_with('/') { dsn.to_string() } else { format!("{dir}/{dsn}") };
        let stem = std::path::Path::new(&file).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        (slug(&stem), read_csv(&file).0.into_iter().map(|h| h.to_lowercase()).collect::<Vec<_>>(), std::path::Path::new(&file).exists())
    });

    let mut out = vec![];
    for page in pages.iter().filter(|p| only.is_none_or(|o| o == p.as_str())) {
        let r = &all[page];
        let mut say = |rec: usize, error: bool, what: String| out.push(Finding { page: page.clone(), rec, error, what });
        if r.is_empty() {
            say(0, true, "the page has no records".into());
            continue;
        }
        if r[0].kind != "page" {
            say(0, true, format!("the first record is a {}, not a page: nothing is drawn", r[0].kind));
        }
        let names = |w: &str| pages.iter().any(|p| slug(p) == slug(w));
        let here = pickable(r, &pages);
        let brought = carried.get(page).cloned().unwrap_or_default();
        let picked = |t: &str| here.iter().any(|x| x == t) || brought.iter().any(|x| x == t);
        let listed = |t: &str| r.iter().any(|x| x.kind == "rows" && table_of(r, x.refr).as_deref() == Some(t));
        let label = |i: usize| if r[i].text.is_empty() { r[i].kind.clone() } else { format!("{} \"{}\"", r[i].kind, r[i].text) };

        for (i, x) in r.iter().enumerate().skip(1) {
            if x.parent >= i {
                say(i, true, format!("{}: its parent is record {}, which is not before it: it is never drawn", label(i), x.parent));
                continue;
            }
            if x.refr >= r.len() {
                say(i, true, format!("{}: refers to record {}, and the page has {}", label(i), x.refr, r.len()));
                continue;
            }
            let to = x.refr;
            let form = form_of(r, i);
            match x.kind.as_str() {
                "table" => {
                    let fields: Vec<String> = (1..r.len()).filter(|&c| r[c].parent == i && r[c].kind == "field").map(|c| r[c].text.to_lowercase()).collect();
                    if fields.is_empty() {
                        say(i, false, format!("{}: has no fields, so its lists have no columns", label(i)));
                    }
                    if let Some(d) = (1..fields.len()).find(|&n| fields[..n].contains(&fields[n])) {
                        say(i, true, format!("{}: two fields are called \"{}\"; they would share one column", label(i), fields[d]));
                    }
                    if fields.iter().any(|f| f == ID) {
                        say(i, true, format!("{}: a field is called {ID}, the name of the hidden row id", label(i)));
                    }
                    if let Some((stem, head, exists)) = &csv {
                        if *stem == slug(&x.text) && *exists {
                            let missing: Vec<&String> = fields.iter().filter(|f| !head.contains(f)).collect();
                            if !missing.is_empty() {
                                say(i, false, format!("{}: {dsn} has no column for {}; they are empty until a row is saved with them", label(i),
                                    missing.iter().map(|m| m.as_str()).collect::<Vec<_>>().join(", ")));
                            }
                        } else if *stem != slug(&x.text) {
                            say(i, false, format!("{}: the app's data file is {dsn}, which is another table; these rows are kept in the viewer's own store", label(i)));
                        }
                    }
                }
                "rows" => {
                    if table_of(r, to).is_none() && r[to].kind != "api" {
                        say(i, true, "rows: does not refer to a table, so it lists nothing".into());
                    }
                    if !x.text.is_empty() && !names(&x.text) {
                        say(i, false, format!("rows: says picking a row opens the page \"{}\", and the app has no such page", x.text));
                    } else if names(&x.text) && x.variant < 2 {
                        say(i, false, format!("rows: names the page \"{}\" but its rows cannot be picked (variant {}), so it never opens", x.text, x.variant));
                    }
                    if x.variant == 2 || x.variant == 3 {
                        let t = table_of(r, to).unwrap_or_default();
                        let used = names(&x.text) || r.iter().enumerate().any(|(c, y)| match y.kind.as_str() {
                            "heading" | "text" | "button" => y.refr != 0 && table_of(r, y.refr).as_deref() == Some(&t) && form_of(r, c).is_none_or(|_| y.kind == "button"),
                            "form" => y.variant == 1 && table_of(r, y.refr).as_deref() == Some(&t),
                            _ => false,
                        });
                        if !used {
                            say(i, false, "rows: a row can be picked, but nothing on the page shows, edits or acts on the picked row".into());
                        }
                    }
                }
                "form" => {
                    if to == 0 {
                        say(i, false, "form: refers to no table, so its values go nowhere".into());
                        continue;
                    }
                    if !(1..r.len()).any(|c| r[c].kind == "save" && r[c].refr == i) {
                        say(i, true, "form: no save button refers to it, so its values are never stored".into());
                    }
                    if !(1..r.len()).any(|c| r[c].refr != 0 && form_of(r, c) == Some(i) && matches!(r[c].kind.as_str(), "input" | "textarea" | "select" | "checkbox")) {
                        say(i, true, "form: none of its controls is bound to a field, so a saved row would be empty".into());
                    }
                    if !x.text.is_empty() && !names(&x.text) {
                        say(i, false, format!("form: says it opens the page \"{}\" once saved, and the app has no such page", x.text));
                    }
                    if x.variant == 1 {
                        match table_of(r, to) {
                            None => say(i, true, "form: it is an editing form but does not refer to a table (an address cannot be edited)".into()),
                            Some(t) if !picked(&t) => say(i, false, format!(
                                "form: it edits the picked row of {t}, but no row of {t} can be picked here: no list on this page lets one be picked and no other page opens this one with a row. It will only ever add")),
                            _ => {}
                        }
                    }
                }
                "save" => {
                    if r[to].kind != "form" {
                        say(i, true, format!("{}: does not refer to a form, so pressing it does nothing", label(i)));
                    }
                }
                "input" | "textarea" | "select" | "checkbox" => match form {
                    Some(f) => {
                        if to == 0 {
                            if r[f].refr != 0 {
                                say(i, false, format!("{}: is in a form but bound to no field, so what is typed is not stored", label(i)));
                            }
                        } else if r[to].kind != "field" || r[to].parent != r[f].refr {
                            say(i, true, format!("{}: is bound to something that is not a field of its form's table", label(i)));
                        }
                    }
                    None if to != 0 => match table_of(r, to) {
                        Some(t) if !listed(&t) => say(i, false, format!("{}: narrows the lists of {t}, and this page has no list of {t}", label(i))),
                        None => say(i, true, format!("{}: is outside a form and refers to something that is not a table or a field", label(i))),
                        _ => {}
                    },
                    None => {
                        if x.kind != "textarea" {
                            say(i, false, format!("{}: is outside a form and wired to nothing: it does not search or narrow anything", label(i)));
                        }
                    }
                },
                "heading" | "text" => {
                    let field = |c: usize| r[c].kind == "field" && r[r[c].parent].kind == "table" && r[c].text.trim().eq_ignore_ascii_case(x.text.trim());
                    if to == 0 && form.is_none() && !x.text.trim().is_empty() && (1..r.len()).any(field) {
                        say(i, false, format!("{}: is labelled like the field \"{}\" but shows nothing: it is not bound to the picked row", label(i), x.text.trim()));
                    }
                    if to != 0 {
                        match table_of(r, to) {
                            Some(t) if r[r[to].parent].kind == "table" && !picked(&t) => say(i, false, format!(
                                "{}: shows a field of the picked row of {t}, but no row of {t} can be picked here; it will always show \"-\"", label(i))),
                            None if r[to].kind != "field" => say(i, true, format!("{}: refers to something that is not a field", label(i))),
                            _ => {}
                        }
                    }
                }
                "button" => {
                    if to != 0 {
                        match table_of(r, to) {
                            None => say(i, true, format!("{}: refers to something it cannot act on (not a table, a yes/no or choice field, or an option of a bound dropdown): pressing it does nothing", label(i))),
                            Some(t) if !picked(&t) => say(i, false, format!("{}: acts on the picked row of {t}, but no row of {t} can be picked here; it will always answer \"pick a row first\"", label(i))),
                            _ => {}
                        }
                    } else if !names(&x.text) && !form.is_some_and(|f| r[f].variant == 1 && r[f].refr != 0) {
                        say(i, false, format!("{}: is wired to nothing and names no page: pressing it does nothing", label(i)));
                    }
                }
                "link" => {
                    if !names(&x.text) {
                        say(i, false, format!("link \"{}\": the app has no page of that name yet", x.text));
                    }
                }
                "stat" => {
                    if to == 0 || (table_of(r, to).is_none() && r[to].kind != "api" && r[r[to].parent].kind != "api") {
                        say(i, true, format!("{}: refers to nothing it can count or add up", label(i)));
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// `records-view --lint DIR [PAGE]`: print the findings, exit 1 if any is an error.
pub fn run(args: &[String]) -> i32 {
    let Some(dir) = args.first() else {
        eprintln!("records-view --lint APP_FOLDER [PAGE]");
        return 2;
    };
    let found = lint(dir, args.get(1).map(String::as_str));
    for f in &found {
        println!("{}:{}: {}: {}", f.page, f.rec, if f.error { "error" } else { "warning" }, f.what);
    }
    let errors = found.iter().filter(|f| f.error).count();
    eprintln!("{} error{}, {} warning{}", errors, if errors == 1 { "" } else { "s" }, found.len() - errors, if found.len() - errors == 1 { "" } else { "s" });
    (errors > 0) as i32
}
