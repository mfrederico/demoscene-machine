"""Training material for app records: a request for a small tool, and the records that build it.

A tool is one or two tables, and for each a form that adds rows, some figures worked out from the
rows, and the list of rows. The request states every table, field, control and label, and a few
fixed rules decide the rest (which control goes with which field type), so there is one right
answer and it can be scored.

Some tools talk to HTTP addresses instead (`console`): they show what an address returns and send
what a form holds. About a quarter of the examples are plain pages from ui/ui_gen.py, so one model
does all three.

    python ui/app_gen.py --show 3        # print a request and its records
    python ui/app_gen.py --check 2000    # every generated tool passes the validator
    python ui/app_gen.py --stream 3      # write tool 3 to /dev/shm/ui_records.txt for the viewer
"""
import argparse
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import applib as al  # noqa: E402
import ui_gen as pg  # noqa: E402

T, N, D, Y, C = al.TEXT, al.NUMBER, al.DATE, al.YESNO, al.CHOICE
# table, one row of it, fields: (name, type, choices or None, long text)
DOMAINS = [
    ("Orders", "order", [("Customer", T), ("Item", T), ("Amount", N), ("Quantity", N), ("Due", D), ("Paid", Y), ("Status", C, ["New", "Packed", "Shipped"]), ("Notes", T, None, True)]),
    ("Tasks", "task", [("Title", T), ("Owner", T), ("Due", D), ("Done", Y), ("Hours", N), ("Priority", C, ["Low", "Medium", "High"]), ("Details", T, None, True)]),
    ("Expenses", "expense", [("What", T), ("Amount", N), ("Date", D), ("Claimed", Y), ("Category", C, ["Travel", "Food", "Tools", "Rent"]), ("Paid by", T)]),
    ("Contacts", "contact", [("Name", T), ("Email", T), ("Phone", T), ("Company", T), ("Met on", D), ("Follow up", Y), ("Kind", C, ["Lead", "Customer", "Partner"])]),
    ("Stock", "item", [("Item", T), ("Count", N), ("Price", N), ("Shelf", T), ("Reorder", Y), ("Checked", D), ("Supplier", T)]),
    ("Bookings", "booking", [("Guest", T), ("Room", T), ("Arrives", D), ("Nights", N), ("Breakfast", Y), ("Rate", N), ("Requests", T, None, True)]),
    ("Invoices", "invoice", [("Client", T), ("Number", T), ("Total", N), ("Sent", D), ("Paid", Y), ("Terms", C, ["On receipt", "14 days", "30 days"])]),
    ("Bugs", "bug", [("Summary", T), ("Reporter", T), ("Found", D), ("Fixed", Y), ("Severity", C, ["Minor", "Major", "Blocker"]), ("Steps", T, None, True), ("Votes", N)]),
    ("Books", "book", [("Title", T), ("Author", T), ("Pages", N), ("Finished", D), ("Read", Y), ("Rating", N), ("Shelf", C, ["Fiction", "History", "Science"])]),
    ("Workouts", "workout", [("Exercise", T), ("Minutes", N), ("Day", D), ("Outdoors", Y), ("Distance", N), ("Effort", C, ["Easy", "Steady", "Hard"])]),
    ("Plants", "plant", [("Name", T), ("Room", T), ("Watered", D), ("Needs sun", Y), ("Height", N), ("Care", T, None, True)]),
    ("Repairs", "repair", [("Device", T), ("Owner", T), ("Fault", T, None, True), ("Cost", N), ("Received", D), ("Ready", Y), ("Stage", C, ["Waiting", "On the bench", "Done"])]),
    ("Students", "student", [("Name", T), ("Class", T), ("Score", N), ("Joined", D), ("Present", Y), ("Level", C, ["Beginner", "Middle", "Advanced"])]),
    ("Visitors", "visitor", [("Name", T), ("Host", T), ("Arrived", D), ("Badge returned", Y), ("Party size", N), ("Reason", C, ["Meeting", "Delivery", "Interview"])]),
    ("Donations", "donation", [("Donor", T), ("Amount", N), ("Given", D), ("Thanked", Y), ("Fund", C, ["General", "Building", "Youth"]), ("Message", T, None, True)]),
    ("Vehicles", "vehicle", [("Plate", T), ("Driver", T), ("Mileage", N), ("Serviced", D), ("On the road", Y), ("Fuel", C, ["Petrol", "Diesel", "Electric"])]),
    ("Shifts", "shift", [("Person", T), ("Day", D), ("Hours", N), ("Covered", Y), ("Place", C, ["Front desk", "Kitchen", "Warehouse"]), ("Note", T, None, True)]),
    ("Leads", "lead", [("Company", T), ("Contact", T), ("Value", N), ("Next call", D), ("Qualified", Y), ("Source", C, ["Referral", "Web", "Event"])]),
    ("Recipes", "recipe", [("Dish", T), ("Serves", N), ("Minutes", N), ("Tried", Y), ("Course", C, ["Starter", "Main", "Dessert"]), ("Method", T, None, True)]),
    ("Subscriptions", "subscription", [("Service", T), ("Monthly cost", N), ("Renews", D), ("Shared", Y), ("Owner", T), ("Plan", C, ["Free", "Standard", "Premium"])]),
    ("Parcels", "parcel", [("Recipient", T), ("Weight", N), ("Posted", D), ("Signed for", Y), ("Carrier", C, ["Post", "Courier", "Bike"]), ("Address", T, None, True)]),
    ("Pets", "pet", [("Name", T), ("Owner", T), ("Age", N), ("Last visit", D), ("Vaccinated", Y), ("Species", C, ["Dog", "Cat", "Rabbit"])]),
]
ADD = ["Add {}", "Save {}", "New {}", "Record {}", "Log {}"]
FORM_T = ["Add {}", "New {}", "Log a new {}"]
STAT_COUNT = ["Total {}", "{} so far", "Number of {}"]
STAT_SUM = ["Total {}", "Sum of {}", "All {}"]
STAT_AVG = ["Average {}", "Typical {}", "Mean {}"]
NOTES = ["Everything is saved on this computer.", "Rows are saved as soon as you add them.", "Deleting a row cannot be undone."]
KIND_OF = {T: "text", N: "number", D: "date", Y: "yes/no", C: "choice"}


class Build(pg.Build):
    """Records as (kind name, parent, variant, ref, words)."""

    def __init__(self):
        self.recs = [("page", 0, 0, 0, "")]

    def add(self, name, parent, variant=0, text="", ref=0):
        self.recs.append((name, parent, variant, ref, text))
        return len(self.recs) - 1


def control(b, form, f, fid):
    """The control for a field. The rule: text -> text input (text area if the field is long text),
    number -> number input, date -> date input, yes/no -> unticked checkbox, choice -> select."""
    name, t = f[0], f[1]
    if t == C:
        s = b.add("select", form, 0, name, fid)
        for o in f[2]:
            b.add("option", s, 0, o)
    elif t == Y:
        b.add("checkbox", form, 0, name, fid)
    elif t == T and len(f) > 3:
        b.add("textarea", form, 0, name, fid)
    else:
        b.add("input", form, {N: 3, D: 5}.get(t, 0), name, fid)


def tool(rng):
    b = Build()
    doms = rng.sample(DOMAINS, 2 if rng.random() < 0.25 else 1)
    data, tables = [], []
    for table, one, pool in doms:                               # the data comes first: everything else refers to it
        fields = rng.sample(pool, rng.randint(2, min(5, len(pool))))
        t = b.add("table", 0, 0, table)
        ids = [b.add("field", t, f[1], f[0]) for f in fields]
        tables.append((table, one, fields, t, ids))
        data.append(f'a table "{table}" with fields ' + ", ".join(
            f[0] + " (" + (KIND_OF[f[1]] if f[1] != C else "choice of " + ", ".join(f[2])) + ("" if len(f) < 4 else ", long") + ")" for f in fields))
    req = "Data: " + "; ".join(data) + "."
    if rng.random() < 0.4:
        dark, brand = rng.random() < 0.5, rng.choice(pg.BRANDS)
        b.add("nav", 0, int(dark), brand)
        req += f' A {"dark" if dark else "light"} nav bar for "{brand}".'
    side = len(tables) == 1 and rng.random() < 0.3              # form and list side by side
    for table, one, fields, t, ids in tables:
        if rng.random() < 0.6:
            b.add("heading", 0, 0, table)
            req += f' A big heading "{table}".'
        nums = [(f, i) for f, i in zip(fields, ids) if f[1] == N]
        stats = []
        if rng.random() < 0.6:
            stats.append((0, t, rng.choice(STAT_COUNT).format(table.lower()), f"count of {table}"))
            for f, i in rng.sample(nums, min(len(nums), rng.randint(0, 2))):
                v = rng.choice([1, 2])
                stats.append((v, i, rng.choice(STAT_SUM if v == 1 else STAT_AVG).format(f[0].lower()), f'{"sum" if v == 1 else "average"} of {f[0]}'))
        if stats:
            g = b.add("grid", 0, len(stats) - 1)
            for v, r, label, _ in stats:
                c = b.add("card", g, 0)
                b.add("stat", c, v, label, r)
            req += f" A {len(stats)}-column grid of plain cards, one figure in each: " + "; ".join(f'{how} labelled "{label}"' for _, _, label, how in stats) + "."
        top = b.add("grid", 0, 1) if side else 0
        raised, title = rng.random() < 0.5, rng.choice(FORM_T).format(one)
        asked = [(f, i) for f, i in zip(fields, ids) if rng.random() < 0.85] or [(fields[0], ids[0])]
        c = b.add("card", top, int(raised))
        b.add("heading", c, 1, title)
        note = rng.choice(NOTES) if rng.random() < 0.2 else None
        if note:
            b.add("alert", c, 0, note)
        form = b.add("form", c, 0, "", t)
        for f, i in asked:
            control(b, form, f, i)
        r = b.add("row", form, 2)
        sv, label = rng.choice([0, 0, 1]), rng.choice(ADD).format(one)
        b.add("save", r, sv, label, form)
        req += (f' {"Beside each other in a 2-column grid: a" if side else "A"} {"raised" if raised else "plain"} card titled "{title}"'
                + (f' with an info alert "{note}"' if note else "") + f" holding a form that adds to {table}, asking for "
                + ", ".join(f[0] for f, _ in asked) + f', with a {"primary" if sv == 0 else "secondary"} save button "{label}" at the right'
                + ("; and a" if side else ". Then a"))
        delete, boxed = rng.random() < 0.6, side or rng.random() < 0.5
        where = b.add("card", top, 0) if boxed else 0
        if boxed and rng.random() < 0.6:
            b.add("heading", where, 2, f"All {table.lower()}")
            req += f' plain card with a small heading "All {table.lower()}" and the'
        elif boxed:
            req += " plain card with the"
        b.add("rows", where, int(delete), "", t)
        req += f' list of {table}{" with delete buttons" if delete else ""}.'
    return "Build this tool. " + req, b.recs


# ---------------------------------------------------------------------- tools that talk to HTTP addresses

HOSTS = ["http://127.0.0.1:7777", "http://127.0.0.1:8080", "http://localhost:3000", "http://localhost:8000", "http://127.0.0.1:5000",
         "http://localhost:9090", "http://192.168.1.20:8123", "http://nas.local:5001", "https://api.example.com", "https://status.example.org/v1",
         "http://printer.local", "http://localhost:11434", "http://127.0.0.1:9200", "https://hooks.example.net"]
# what an address returns: path, title, keys (name, type)
READS = [("/status", "Status", [("state", T), ("frames", N), ("paused", Y), ("lease.owner", T), ("screen.scale", N), ("steps", N), ("error", T)]),
         ("/health", "Health", [("ok", Y), ("uptime", N), ("version", T), ("load", N)]),
         ("/api/jobs", "Jobs", [("id", N), ("name", T), ("state", T), ("progress", N), ("owner", T), ("failed", Y)]),
         ("/metrics", "Metrics", [("cpu", N), ("memory.used", N), ("memory.free", N), ("requests", N), ("errors", N)]),
         ("/api/sensors", "Sensors", [("room", T), ("temp_c", N), ("humidity", N), ("battery", N), ("online", Y)]),
         ("/queue", "Queue", [("depth", N), ("oldest_s", N), ("workers", N), ("stalled", Y)]),
         ("/api/devices", "Devices", [("name", T), ("ip", T), ("last_seen", T), ("online", Y), ("signal", N)]),
         ("/v1/models", "Models", [("name", T), ("size", N), ("loaded", Y), ("family", T)]),
         ("/api/builds", "Builds", [("branch", T), ("commit", T), ("passed", Y), ("seconds", N), ("author", T)]),
         ("/printer/state", "Printer", [("status", T), ("nozzle.temp", N), ("bed.temp", N), ("progress", N), ("printing", Y)]),
         ("/api/users", "Users", [("login", T), ("email", T), ("admin", Y), ("posts", N)]),
         ("/weather/now", "Weather", [("summary", T), ("temp_c", N), ("wind.speed", N), ("raining", Y)])]
# what an address accepts: path, title, verb for the button, keys
SENDS = [("/step", "Send a step", "Send", [("do", C, ["click", "move", "type", "press"]), ("x", N), ("y", N), ("text", T), ("button", C, ["left", "right", "middle"])]),
         ("/lease", "Take the lease", "Take lease", [("agent", T), ("ttl", N), ("note", T)]),
         ("/release", "Release the lease", "Release", [("agent", T)]),
         ("/clipboard", "Set the clipboard", "Set", [("text", T, None, True)]),
         ("/api/jobs", "Start a job", "Start", [("name", T), ("priority", C, ["low", "normal", "high"]), ("dry_run", Y), ("retries", N)]),
         ("/notify", "Send a notice", "Notify", [("title", T), ("body", T, None, True), ("urgent", Y)]),
         ("/api/lights", "Set the lights", "Apply", [("room", T), ("on", Y), ("level", N), ("scene", C, ["day", "evening", "night"])]),
         ("/print", "Print a label", "Print", [("text", T), ("copies", N), ("size", C, ["small", "wide"])]),
         ("/api/messages", "Post a message", "Post", [("channel", T), ("text", T, None, True), ("pin", Y)]),
         ("/restart", "Restart the service", "Restart", [("service", T), ("force", Y)]),
         ("/api/tickets", "Open a ticket", "Open", [("subject", T), ("details", T, None, True), ("severity", C, ["low", "high"])])]
SHOTS = ["/screenshot", "/screenshot?scale=0.5", "/camera/front.jpg", "/snapshot.png", "/graph.png", "/preview"]
EVERY = ["once", "every 2 seconds", "every 10 seconds"]


def console(rng):
    b = Build()
    host = rng.choice(HOSTS)
    reads = rng.sample(READS, rng.choice([0, 1, 1, 1, 2]))
    sends = rng.sample(SENDS, rng.choice([0, 1, 1, 2, 3]) if reads else rng.choice([1, 2]))
    data, got, put = [], [], []
    describe = lambda fields: ", ".join(
        f[0] + " (" + (KIND_OF[f[1]] if f[1] != C else "choice of " + ", ".join(f[2])) + ("" if len(f) < 4 else ", long") + ")" for f in fields)
    for path, title, pool in reads:                             # the addresses come first: everything else refers to them
        fields, how = rng.sample(pool, rng.randint(2, min(5, len(pool)))), rng.randrange(3)
        a = b.add("api", 0, how, host + path)
        got.append((path, title, fields, a, [b.add("field", a, f[1], f[0]) for f in fields]))
        data.append(f"read {host + path} {EVERY[how]}, keys {describe(fields)}")
    for path, title, verb, pool in sends:
        fields = rng.sample(pool, rng.randint(1, min(4, len(pool))))
        a = b.add("api", 0, al.POST, host + path)
        put.append((path, title, verb, fields, a, [b.add("field", a, f[1], f[0]) for f in fields]))
        data.append(f"send to {host + path}, keys {describe(fields)}")
    req = "Addresses: " + "; ".join(data) + "."
    if rng.random() < 0.4:
        dark, brand = rng.random() < 0.5, rng.choice(pg.BRANDS)
        b.add("nav", 0, int(dark), brand)
        req += f' A {"dark" if dark else "light"} nav bar for "{brand}".'
    if rng.random() < 0.4:
        shot, live = host + rng.choice(SHOTS), rng.random() < 0.6
        b.add("picture", 0, int(live), shot)
        req += f' A picture from {shot}{", reloaded every 2 seconds" if live else ""}.'
    for path, title, fields, a, ids in got:
        if rng.random() < 0.5:
            b.add("heading", 0, 1, title)
            req += f' A heading "{title}".'
        shown = rng.sample(list(zip(fields, ids)), rng.randint(1, min(4, len(fields))))
        if rng.random() < 0.75:                                 # the values as figures
            g = b.add("grid", 0, len(shown) - 1)
            parts = []
            for f, i in shown:
                c = b.add("card", g, 0)
                v = rng.choice([1, 2, 3, 3]) if f[1] == N else 3
                label = f[0].split(".")[-1].replace("_", " ").capitalize() if v == 3 else rng.choice(STAT_SUM if v == 1 else STAT_AVG).format(f[0])
                b.add("stat", c, v, label, i)
                parts.append(f'{["", "sum", "average", "value"][v]} of {f[0]} labelled "{label}"')
            req += f" A {len(shown)}-column grid of plain cards, one figure in each, from {path}: " + "; ".join(parts) + "."
        if rng.random() < 0.5:
            c = b.add("card", 0, 0)
            b.add("rows", c, 0, "", a)
            req += f" A plain card with the list of what {path} returns."
    side = len(put) == 2 and rng.random() < 0.4
    top = b.add("grid", 0, 1) if side else 0
    if side:
        req += " Beside each other in a 2-column grid:"
    for path, title, verb, fields, a, ids in put:
        raised = rng.random() < 0.5
        c = b.add("card", top, int(raised))
        b.add("heading", c, 1, title)
        form = b.add("form", c, 0, "", a)
        for f, i in zip(fields, ids):
            control(b, form, f, i)
        r = b.add("row", form, 2)
        sv = rng.choice([0, 0, 1])
        b.add("save", r, sv, verb, form)
        req += (f' A {"raised" if raised else "plain"} card titled "{title}" holding a form that sends to {path}, asking for '
                + ", ".join(f[0] for f in fields) + f', with a {"primary" if sv == 0 else "secondary"} save button "{verb}" at the right.')
    return "Build this tool. " + req, b.recs


def example(seed, p_page=0.25, p_console=0.35):
    """-> (request, records). records = [(kind name, parent, variant, ref, words)], record 0 is the page."""
    rng = random.Random(seed)
    if rng.random() < p_page:
        req, recs = pg.page(seed)
        return req, [(n, p, v, 0, t) for n, p, v, t in recs]
    while True:
        req, recs = (console if rng.random() < p_console else tool)(rng)
        if len(recs) <= 60:
            return req, recs


def check(recs):
    app = al.App()
    for n, p, v, r, t in recs:
        assert app.add(al.KIND[n], p, v, r) == al.OK, (n, p, v, r, t, len(app.records))
        app.say(t)
    return app


def listing(recs):
    return "".join(f"{i}: {n} {p} {v} {r}{' ' + t if t else ''}\n" for i, (n, p, v, r, t) in enumerate(recs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=None)
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--stream", type=int, default=None)
    ap.add_argument("--console", type=float, default=0.35, help="share of tools that talk to HTTP addresses (1 = only those)")
    ap.add_argument("--out", default="/dev/shm/ui_records.txt")
    a = ap.parse_args()
    if a.show is not None:
        req, recs = example(a.show, 0.0, a.console)
        print(req + "\n\n" + listing(recs))
    if a.check:
        n = [len(check(example(s)[1]).records) for s in range(a.check)]
        print(f"{a.check} examples valid; records min {min(n)} mean {sum(n) / len(n):.1f} max {max(n)}")
    if a.stream is not None:
        pathlib.Path(a.out).write_text(check(example(a.stream, 0.0, a.console)[1]).stream())
        print("wrote", a.out)
