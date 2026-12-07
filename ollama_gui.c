/*
 * ollama_gui.c — single-file GTK4 chat client for local Ollama and the
 * cloud APIs of OpenAI, Anthropic and Google Gemini, with a provider
 * pad for API keys.
 *
 * Build dependencies (Debian/Ubuntu):
 *
 *   sudo apt install build-essential pkg-config libgtk-4-dev \
 *                    libjson-glib-dev libcurl4-openssl-dev \
 *                    libpoppler-glib-dev
 *
 * Compile:
 *
 *   gcc -O2 -Wall -o cloud-chat ollama_gui.c \
 *       $(pkg-config --cflags --libs gtk4 json-glib-1.0 libcurl poppler-glib)
 *
 * Requires GTK 4.10 or newer (GtkAlertDialog) and libcurl 7.66 or
 * newer (curl_multi_poll).
 *
 * Optional at run time (each feature says what is missing when it is):
 *
 *   sudo apt install texlive-latex-base texlive-latex-recommended  # math
 *   sudo apt install libreoffice-writer libreoffice-calc \
 *                    libreoffice-impress            # .doc .rtf .ppt .xls …
 *   sudo apt install antiword catdoc                # faster .doc .ppt .xls
 *   sudo apt install tesseract-ocr tesseract-ocr-nor  # scanned PDF pages
 *
 * If it ever stops with "Trace/breakpoint trap", the GLib message
 * printed just above that line names the cause (GLib ends a program
 * that way on a fatal error). A backtrace: gdb -batch -ex run -ex bt
 * ./cloud-chat. GTK's settings schemas missing is caught at start-up
 * (see gtk_schemas_ok).
 *
 * Chat tabs: Ctrl+T opens one (or the + at the end of the tab bar), each
 * with its own provider, model and parameters; Ctrl+PageUp / PageDown (and
 * Ctrl+Tab) switch, Ctrl+W closes. API keys and hosts are shared by all
 * tabs. Web addresses in the transcript open in the default browser.
 *
 * A reply whose connection breaks ("Transferred a partial file": Ollama
 * crashing or restarting, a proxy, a cloud model's upstream) is resumed
 * where it stopped, or the turn sent again, at most twice; the note says
 * what happened to Ollama, with the line from its journal when readable.
 *
 * The canonical conversation format is Ollama's (role/content/images);
 * it is translated on the wire for each vendor. Streaming runs on a
 * worker thread; no GTK call is ever made off the main thread.
 * Attachments: images go out as base64 image parts (PNG/JPEG/GIF/WebP
 * as-is, other formats re-encoded to PNG); UTF-8 text files are inlined
 * into the user turn as <file name="...">...</file>. Documents are
 * inlined the same way as their text: PDF through poppler (one
 * "[page N]" marker per page; a page without a text layer is read by
 * tesseract when it is installed, else sent as an image, at most 8 of
 * them), DOCX, PPTX, XLSX, ODT/ODS/ODP and EPUB read in
 * process, and .doc, .rtf, .ppt, .xls and the rest through antiword /
 * catdoc / xls2csv when installed, else LibreOffice (headless, its own
 * profile), pandoc as a last resort. Files are read on a worker thread;
 * the status line counts pages, and Clear stops a long read. The typed
 * question goes after the files in the user turn.
 * Ollama's context ("Context", default auto) is sized to the conversation
 * because Ollama's own default is 4k tokens below 24 GiB of VRAM and a
 * longer prompt is cut from the front without notice: num_ctx grows in
 * steps of 8192 up to the model's trained length (/api/show), and a note
 * says when even that is not enough.
 * Math: LaTeX in a reply ($…$, $$…$$, \(…\), \[…\] and the amsmath
 * display environments, never inside code) is typeset with pdflatex and
 * shown as a picture in the theme's text colour, inline formulas sitting
 * on the text baseline. Formulas are batched (one pdflatex run per
 * paragraph or so, ~0.1–0.4 s), cached, and checked first: no file
 * access, no definitions, balanced braces. Copying a selection copies
 * the LaTeX back. The history keeps the source, so saving is unchanged.
 * Markdown: replies are shown formatted line by line as they stream —
 * headings, bold/italic/strike, inline code and fenced blocks (language
 * label, shaded), lists and task lists, quotes, rules, clickable links,
 * and tables as a grid (once the whole table has arrived). Markup is
 * hidden with an invisible tag, never deleted, so copying gives the
 * Markdown back; formulas and code are left alone by the parser.
 * Saving: "Save chat…" first asks for the chat's name and format
 * (Markdown, or the canonical JSON history); the name becomes the file
 * name, the title inside the file and the window title. "Save code…"
 * lists the fenced code blocks of the latest reply that has any, each
 * with an editable file name and a tick box; one block then goes through
 * a save dialog, several into a chosen folder. Both remember the folder
 * last used (config).
 * Transcript: both your turns and the replies are full-width bubbles
 * (yours tinted blue, with a "You" caption); a reply's thinking sits
 * behind a collapsed "+ Thinking" toggle.
 * Responsiveness: the reply bubble is created the moment Send is pressed
 * and shows a running "waiting for the model…" time until the first
 * delta; nothing slow runs on the main loop in the send path (the
 * request JSON is built on the worker thread, the config write is
 * debounced). The chat connection is kept alive between turns, Stop is
 * noticed within 50 ms, and the status line reports time to first token
 * and tokens per second. Ollama requests carry keep_alive ("Keep
 * loaded", default 30m) so the model is not unloaded between turns.
 * Parameters: each sampling parameter has an on/off switch; thinking and
 * effort can be left at the model default (omitted from the request).
 * Output length: "Max tokens" is off by default, so OpenAI, Gemini and
 * Ollama get their model maximum. Anthropic, where the field is
 * mandatory, gets 32000 (64000 with thinking on), clamped to 21333 for
 * non-streaming requests as the API demands. When an API answers that
 * the value is above the model's limit, that limit is learned (shown
 * under Parameters, saved in the config, resettable) and the turn is
 * resent with it. Auto-continue: a reply that still ends because of the
 * token limit is extended automatically — the partial reply is kept, a
 * "continue" nudge is sent, and the continuation is appended to the
 * same bubble and merged into the same history turn (up to 8 times).
 * Auto-adapt: when an API answers HTTP 400/422 naming a parameter, that
 * parameter is remembered as unsupported for that provider/model (saved
 * in the config, shown under Parameters, resettable) and the turn is
 * resent without it.
 * Web search: the "Web search" tick box gives the model live web access
 * through each vendor's own mechanism. Gemini gets the google_search
 * tool, Anthropic the web_search server tool, OpenAI web_search_options
 * (which /chat/completions only accepts on its search models, so the
 * box reports when the typed model cannot use it) — for those three the
 * vendor runs the search inside the one request. Ollama has no
 * server-side search: the model is given web_search / web_fetch tool
 * declarations, and this client executes the calls itself against
 * ollama.com (Bearer: the key in the provider pad, which for Ollama is
 * an ollama.com key used for nothing else), feeds the results back as
 * tool turns and resends, up to 4 rounds per turn. "Check" probes what
 * is actually available for the current provider and model; a tool the
 * API refuses is learned like any other parameter and dropped.
 * Layout: settings on the left on two tabs, "Provider & model" (provider,
 * key, host, model, system prompt, which takes the free height) and
 * "Parameters"; the tab last shown is remembered. The chat on the right,
 * with New chat beside Save chat.
 * Config: ~/.config/ollama-gui/config.ini (chmod 600). API keys are
 * stored there in plain text ONLY if "Remember keys" is checked. The
 * last model name is remembered per provider.
 */

#include <gtk/gtk.h>
#include <json-glib/json-glib.h>
#include <curl/curl.h>
#include <poppler.h>
#include <glib/gstdio.h>
#include <signal.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

#if GLIB_CHECK_VERSION(2, 74, 0)
#define APP_FLAGS G_APPLICATION_DEFAULT_FLAGS
#else
#define APP_FLAGS G_APPLICATION_FLAGS_NONE
#endif

/* bytes of a streamed body kept for HTTP error reports */
#define ERR_BODY_CAP (64 * 1024)

/* how often (ms) a running request looks at the Stop flag while the
 * server is silent */
#define STOP_POLL_MS 50

/* edge zone (px) and max speed (px/tick) for drag-select auto-scroll */
#define AUTO_SCROLL_EDGE  48.0
#define AUTO_SCROLL_SPEED 28.0

#define APP_TITLE "ollama-gui — Ollama · OpenAI · Anthropic · Gemini"

/* auto-continue after the output-token limit, and auto-adapt resends */
#define MAX_CONTINUES      8u
#define MAX_ADAPT_RETRIES  6u
#define MAX_NET_RETRIES    2u     /* resends after a dropped connection, per turn */
#define OLLAMA_BACK_WAIT_MS 15000 /* a restarting Ollama (systemd: 3 s + start-up) */

/* ---- web search ---------------------------------------------------- */

/* Ollama runs no tools itself: the model asks, this client searches and
 * answers, and the turn is resent. One turn may do that this often. */
#define MAX_TOOL_ROUNDS    4u

/* Ollama's own search service (an ollama.com account, free tier) */
#define OLLAMA_SEARCH_URL  "https://ollama.com/api/web_search"
#define OLLAMA_FETCH_URL   "https://ollama.com/api/web_fetch"
#define OLLAMA_SEARCH_MAX  5          /* results per query: max 10       */
#define TOOL_RESULT_CAP    8000       /* chars of a tool result kept     */
#define SEARCH_HTTP_TIMEOUT 45L

/* Anthropic's server tool. 20250305 is the version every surface takes
 * (first party, Bedrock, Vertex, Foundry); the later ones only add
 * dynamic filtering and response-inclusion controls, unused here. */
#define ANTHROPIC_SEARCH_TOOL     "web_search_20250305"
#define ANTHROPIC_SEARCH_MAX_USES 5

/* Ollama's context default silently truncates search results, which run
 * to thousands of tokens, so a floor is set when searching is on. */
#define OLLAMA_SEARCH_NUM_CTX 32768

/* Ollama's own context is small (4k on machines with less than 24 GiB of
 * VRAM) and a longer prompt is cut from the front without a word to the
 * client. So the context is sized to the conversation ("auto"): in steps
 * of OLLAMA_CTX_STEP, with room for the reply, never smaller than what the
 * model already runs with (every change reloads it), at most what the
 * model was trained for (/api/show). */
#define OLLAMA_CTX_STEP     8192
#define OLLAMA_CTX_REPLY    4096     /* kept free for the reply and thinking */
#define OLLAMA_SERVER_CTX   4096     /* assumed when num_ctx is not sent */

/* Anthropic: max_tokens is mandatory; these are used when "Max tokens"
 * is switched off. Non-streaming requests above 21333 are refused. */
#define ANTHROPIC_MAX_DEFAULT        32000
#define ANTHROPIC_MAX_DEFAULT_THINK  64000
#define ANTHROPIC_MAX_NONSTREAM      21333

static const char CONTINUE_PROMPT[] =
    "Continue exactly where you left off, without repeating anything you "
    "already wrote and without any preamble.";

/* ================================================================== */
/*  provider table                                                    */
/* ================================================================== */

typedef enum {
    PROV_OLLAMA = 0,     /* local, canonical format */
    PROV_OPENAI,          /* api.openai.com + any compatible server */
    PROV_ANTHROPIC,
    PROV_GOOGLE,
    PROV_COUNT
} ProvId;

typedef struct {
    const char *id_name;        /* config key            */
    const char *label;          /* drop-down label       */
    const char *default_host;
    const char *default_model;
} ProvInfo;

static const ProvInfo PROV[PROV_COUNT] = {
    [PROV_OLLAMA]    = { "ollama",    "Ollama (local)",
                         "http://localhost:11434", "" },
    [PROV_OPENAI]    = { "openai",    "OpenAI / compatible",
                         "https://api.openai.com/v1", "gpt-4o-mini" },
    [PROV_ANTHROPIC] = { "anthropic", "Anthropic (Claude)",
                         "https://api.anthropic.com/v1", "claude-sonnet-4-5" },
    [PROV_GOOGLE]    = { "google",    "Google (Gemini)",
                         "https://generativelanguage.googleapis.com/v1beta",
                         "gemini-2.5-flash" },
};

static const ProvInfo *prov_get(ProvId id)
{
    return &PROV[(id < PROV_COUNT) ? id : PROV_OLLAMA];
}

/* ================================================================== */
/*  canonical history entry                                           */
/* ================================================================== */

/* Entries are reference counted and never edited once they are in the
 * history: a request shares them with the worker thread that serialises
 * it, so a change always replaces the entry (see sync_system() and
 * history_absorb_reply()). */
typedef struct {
    gint      refs;      /* g_atomic */
    char     *role;      /* "system" | "user" | "assistant" | "tool" */
    char     *text;
    GPtrArray *images;   /* char* base64, may be NULL */
    /* web search on Ollama, where the client runs the tools: an
     * assistant turn may carry the calls it asked for, and the tool
     * turns that answer them carry the tool's name. Both are NULL for
     * every ordinary turn, and only Ollama is sent them. */
    char     *tool_calls;   /* serialised JSON array, or NULL */
    char     *tool_name;    /* role "tool": which tool answered */
} Msg;

static Msg *msg_new(const char *role, const char *text)
{
    Msg *m = g_new0(Msg, 1);

    m->refs = 1;
    m->role = g_strdup(role ? role : "user");
    m->text = g_strdup(text ? text : "");
    return m;
}

/* the model's request for tools, kept so it can be replayed */
static Msg *msg_new_tool_request(const char *text, const char *calls_json)
{
    Msg *m = msg_new("assistant", text);

    m->tool_calls = g_strdup(calls_json);
    return m;
}

/* one tool's answer, as the model is shown it */
static Msg *msg_new_tool_result(const char *tool, const char *text)
{
    Msg *m = msg_new("tool", text);

    m->tool_name = g_strdup(tool ? tool : "tool");
    return m;
}

static gboolean msg_is_tool(const Msg *m)
{
    return m && (!g_strcmp0(m->role, "tool") || m->tool_calls != NULL);
}

static Msg *msg_ref(Msg *m)
{
    g_atomic_int_inc(&m->refs);
    return m;
}

static void msg_unref(gpointer p)
{
    Msg *m = p;

    if (!m || !g_atomic_int_dec_and_test(&m->refs))
        return;
    g_free(m->role);
    g_free(m->text);
    g_free(m->tool_calls);
    g_free(m->tool_name);
    if (m->images)
        g_ptr_array_unref(m->images);
    g_free(m);
}

/* ================================================================== */
/*  small json helpers                                                */
/* ================================================================== */

static const char *j_str(JsonObject *o, const char *k)
{
    JsonNode *n;

    if (!o || !json_object_has_member(o, k))
        return NULL;
    n = json_object_get_member(o, k);
    return JSON_NODE_HOLDS_VALUE(n) ? json_node_get_string(n) : NULL;
}

static gint64 j_int(JsonObject *o, const char *k, gint64 d)
{
    JsonNode *n;

    if (!o || !json_object_has_member(o, k))
        return d;
    n = json_object_get_member(o, k);
    return JSON_NODE_HOLDS_VALUE(n) ? json_node_get_int(n) : d;
}

static gboolean j_bool(JsonObject *o, const char *k)
{
    JsonNode *n;

    if (!o || !json_object_has_member(o, k))
        return FALSE;
    n = json_object_get_member(o, k);
    return JSON_NODE_HOLDS_VALUE(n) ? json_node_get_boolean(n) : FALSE;
}

static JsonObject *j_obj(JsonObject *o, const char *k)
{
    JsonNode *n;

    if (!o || !json_object_has_member(o, k))
        return NULL;
    n = json_object_get_member(o, k);
    return JSON_NODE_HOLDS_OBJECT(n) ? json_node_get_object(n) : NULL;
}

static JsonArray *j_arr(JsonObject *o, const char *k)
{
    JsonNode *n;

    if (!o || !json_object_has_member(o, k))
        return NULL;
    n = json_object_get_member(o, k);
    return JSON_NODE_HOLDS_ARRAY(n) ? json_node_get_array(n) : NULL;
}

static char *node_to_string(JsonNode *n, gboolean pretty)
{
    JsonGenerator *g = json_generator_new();
    char *s;

    json_generator_set_root(g, n);
    json_generator_set_pretty(g, pretty);
    if (pretty)
        json_generator_set_indent(g, 2);
    s = json_generator_to_data(g, NULL);
    g_object_unref(g);
    return s;
}

static char *j_ser(JsonNode *n)
{
    return node_to_string(n, FALSE);
}

/* {"error":"..."} or {"error":{"message":"..."}} -> message */
static char *err_text(JsonObject *o)
{
    JsonNode *n;
    const char *s = NULL;

    if (!o || !json_object_has_member(o, "error"))
        return NULL;
    n = json_object_get_member(o, "error");
    if (JSON_NODE_HOLDS_VALUE(n))
        s = json_node_get_string(n);
    else if (JSON_NODE_HOLDS_OBJECT(n))
        s = j_str(json_node_get_object(n), "message");
    return g_strdup(s ? s : "unknown API error");
}

/* base64 magic bytes -> MIME (attachments carry no extension here) */
static const char *image_mime(const char *b64)
{
    if (!b64)                            return "image/png";
    if (g_str_has_prefix(b64, "/9j/"))  return "image/jpeg";
    if (g_str_has_prefix(b64, "R0lGOD")) return "image/gif";
    if (g_str_has_prefix(b64, "UklGR"))  return "image/webp";
    return "image/png";
}

static char *strip_host(const char *host, const char *dflt)
{
    char *s;
    gsize n;

    if (!host || !*host)
        host = dflt;
    s = g_strstrip(g_strdup(host));
    n = strlen(s);
    while (n && s[n - 1] == '/')
        s[--n] = '\0';
    return s;
}

/* ================================================================== */
/*  per-provider message builders                                     */
/* ================================================================== */

/* a stored JSON fragment (Ollama tool calls) back into a node */
static JsonNode *parse_json_node(const char *json)
{
    JsonParser *p = json_parser_new();
    JsonNode *out = NULL;

    if (json && *json && json_parser_load_from_data(p, json, -1, NULL)) {
        JsonNode *rn = json_parser_get_root(p);

        if (rn)
            out = json_node_copy(rn);
    }
    g_object_unref(p);
    return out;
}

/* OpenAI understands "system" natively — pass history through. The tool
 * turns of an Ollama search are left out: they are Ollama's own shape,
 * and the reply they produced is in the history on its own. */
static JsonArray *openai_messages(GPtrArray *hist)
{
    JsonArray *out = json_array_new();
    guint i, k;

    if (!hist)
        return out;
    for (i = 0; i < hist->len; i++) {
        Msg *m = g_ptr_array_index(hist, i);
        JsonObject *msg;

        if (msg_is_tool(m))
            continue;
        msg = json_object_new();
        json_object_set_string_member(msg, "role", m->role ? m->role : "user");
        if (m->images && m->images->len > 0) {
            JsonArray *parts = json_array_new();

            if (m->text && *m->text) {
                JsonObject *t = json_object_new();
                json_object_set_string_member(t, "type", "text");
                json_object_set_string_member(t, "text", m->text);
                json_array_add_object_element(parts, t);
            }
            for (k = 0; k < m->images->len; k++) {
                const char *b64 = g_ptr_array_index(m->images, k);
                JsonObject *img = json_object_new(), *iu = json_object_new();
                char *url = g_strdup_printf("data:%s;base64,%s",
                                            image_mime(b64), b64);

                json_object_set_string_member(img, "type", "image_url");
                json_object_set_string_member(iu, "url", url);
                json_object_set_object_member(img, "image_url", iu);
                json_array_add_object_element(parts, img);
                g_free(url);
            }
            json_object_set_array_member(msg, "content", parts);
        } else {
            json_object_set_string_member(msg, "content", m->text ? m->text : "");
        }
        json_array_add_object_element(out, msg);
    }
    return out;
}

/* Anthropic: system goes top-level, turns must strictly alternate
 * user/assistant and start with "user" — so consecutive same-role
 * turns are merged and a leading assistant turn gets a synthetic
 * user turn in front of it. */
typedef struct {
    const char *role;      /* static string */
    GString    *text;
    GPtrArray  *imgs;      /* borrowed const char* */
} ABucket;

static void abucket_free(gpointer p)
{
    ABucket *b = p;

    g_string_free(b->text, TRUE);
    g_ptr_array_unref(b->imgs);
    g_free(b);
}

static JsonArray *anthropic_messages(GPtrArray *hist, GString *system)
{
    GPtrArray *bk;
    JsonArray *out = json_array_new();
    ABucket *cur = NULL;
    guint i, k;

    if (!hist)
        return out;
    bk = g_ptr_array_new_with_free_func(abucket_free);
    for (i = 0; i < hist->len; i++) {
        Msg *m = g_ptr_array_index(hist, i);
        const char *role;

        if (!m->role || msg_is_tool(m))
            continue;
        if (!strcmp(m->role, "system")) {
            if (m->text && *m->text) {
                if (system->len)
                    g_string_append_c(system, '\n');
                g_string_append(system, m->text);
            }
            continue;
        }
        role = strcmp(m->role, "assistant") ? "user" : "assistant";
        if ((!m->text || !*m->text) && (!m->images || m->images->len == 0))
            continue;                              /* empty turns rejected */
        if (!cur || strcmp(cur->role, role)) {
            cur = g_new0(ABucket, 1);
            cur->role = role;
            cur->text = g_string_new(NULL);
            cur->imgs = g_ptr_array_new();
            g_ptr_array_add(bk, cur);
        }
        if (m->text && *m->text) {
            if (cur->text->len)
                g_string_append_c(cur->text, '\n');
            g_string_append(cur->text, m->text);
        }
        if (m->images)
            for (k = 0; k < m->images->len; k++)
                g_ptr_array_add(cur->imgs,
                                (gpointer)g_ptr_array_index(m->images, k));
    }

    if (bk->len &&
        strcmp(((ABucket *)g_ptr_array_index(bk, 0))->role, "user")) {
        ABucket *u = g_new0(ABucket, 1);

        u->role = "user";
        u->text = g_string_new("Continue this conversation:");
        u->imgs = g_ptr_array_new();
        g_ptr_array_insert(bk, 0, u);
    }

    for (i = 0; i < bk->len; i++) {
        ABucket *b = g_ptr_array_index(bk, i);
        JsonObject *msg = json_object_new();
        JsonArray *content = json_array_new();

        json_object_set_string_member(msg, "role", b->role);
        if (b->text->len) {
            JsonObject *t = json_object_new();
            json_object_set_string_member(t, "type", "text");
            json_object_set_string_member(t, "text", b->text->str);
            json_array_add_object_element(content, t);
        }
        for (k = 0; k < b->imgs->len; k++) {
            const char *b64 = g_ptr_array_index(b->imgs, k);
            JsonObject *ib = json_object_new(), *src = json_object_new();

            json_object_set_string_member(ib, "type", "image");
            json_object_set_string_member(src, "type", "base64");
            json_object_set_string_member(src, "media_type", image_mime(b64));
            json_object_set_string_member(src, "data", b64);
            json_object_set_object_member(ib, "source", src);
            json_array_add_object_element(content, ib);
        }
        json_object_set_array_member(msg, "content", content);
        json_array_add_object_element(out, msg);
    }
    g_ptr_array_free(bk, TRUE);
    return out;
}

/* Gemini: "assistant"->"model", system -> systemInstruction */
static JsonArray *gemini_contents(GPtrArray *hist, GString *system)
{
    JsonArray *out = json_array_new();
    guint i, k;

    if (!hist)
        return out;
    for (i = 0; i < hist->len; i++) {
        Msg *m = g_ptr_array_index(hist, i);
        const char *grole;
        JsonObject *msg;
        JsonArray *parts;

        if (!m->role || msg_is_tool(m))
            continue;
        if (!strcmp(m->role, "system")) {
            if (m->text && *m->text) {
                if (system->len)
                    g_string_append_c(system, '\n');
                g_string_append(system, m->text);
            }
            continue;
        }
        if ((!m->text || !*m->text) && (!m->images || m->images->len == 0))
            continue;
        grole = strcmp(m->role, "assistant") ? "user" : "model";

        msg = json_object_new();
        json_object_set_string_member(msg, "role", grole);
        parts = json_array_new();
        if (m->text && *m->text) {
            JsonObject *t = json_object_new();
            json_object_set_string_member(t, "text", m->text);
            json_array_add_object_element(parts, t);
        }
        if (m->images)
            for (k = 0; k < m->images->len; k++) {
                const char *b64 = g_ptr_array_index(m->images, k);
                JsonObject *ip = json_object_new(), *inl = json_object_new();

                json_object_set_string_member(inl, "mime_type", image_mime(b64));
                json_object_set_string_member(inl, "data", b64);
                json_object_set_object_member(ip, "inline_data", inl);
                json_array_add_object_element(parts, ip);
            }
        json_object_set_array_member(msg, "parts", parts);
        json_array_add_object_element(out, msg);
    }
    return out;
}

/* Ollama: verbatim copy of the canonical history. Tool turns are only
 * replayed while the tools are declared — an answered call is fine, a
 * call with no declaration behind it is not, so when searching is off
 * (or has been refused for this model) the whole exchange is left out. */
static JsonArray *ollama_messages(GPtrArray *hist, gboolean keep_tools)
{
    JsonArray *out = json_array_new();
    guint i, k;

    if (!hist)
        return out;
    for (i = 0; i < hist->len; i++) {
        Msg *m = g_ptr_array_index(hist, i);
        JsonObject *nm;

        if (!keep_tools && msg_is_tool(m))
            continue;
        nm = json_object_new();
        json_object_set_string_member(nm, "role", m->role ? m->role : "user");
        json_object_set_string_member(nm, "content", m->text ? m->text : "");
        if (m->tool_calls) {
            JsonNode *calls = parse_json_node(m->tool_calls);

            if (calls)
                json_object_set_member(nm, "tool_calls", calls);
        }
        if (m->tool_name)
            json_object_set_string_member(nm, "tool_name", m->tool_name);
        if (m->images && m->images->len) {
            JsonArray *imgs = json_array_new();

            for (k = 0; k < m->images->len; k++)
                json_array_add_string_element(imgs,
                    g_ptr_array_index(m->images, k));
            json_object_set_array_member(nm, "images", imgs);
        }
        json_array_add_object_element(out, nm);
    }
    return out;
}

/* ================================================================== */
/*  request assembly                                                  */
/* ================================================================== */

typedef struct {
    char  *url;
    char  *body;      /* JSON to POST                        */
    char **headers;   /* NULL-terminated "Name: value" list */
    guint  sent;      /* P_* / S_* bits actually put in the body */
    int    max_sent;  /* output-token limit in the body, 0 = none */
    int    num_ctx;   /* Ollama: context in the body, 0 = server default */
    gint64 ctx_need;  /* Ollama: estimated tokens the turn needs */
} ProvRequest;

static void header_add(char ***hdrs, const char *fmt, ...)
{
    va_list ap;
    char *line;
    guint n = 0;

    va_start(ap, fmt);
    line = g_strdup_vprintf(fmt, ap);
    va_end(ap);
    if (*hdrs)
        while ((*hdrs)[n])
            n++;
    *hdrs = g_renew(char *, *hdrs, n + 2);
    (*hdrs)[n] = line;
    (*hdrs)[n + 1] = NULL;
}

static void prov_request_free(ProvRequest *r)
{
    char **h;

    if (!r)
        return;
    if (r->headers)
        for (h = r->headers; *h; h++)
            g_free(*h);
    g_free(r->headers);
    g_free(r->url);
    g_free(r->body);
    g_free(r);
}

/* parameter switches, and per-model quirks learned from HTTP 400s */
enum {
    P_TEMP      = 1u << 0,
    P_TOPP      = 1u << 1,
    P_MAXTOK    = 1u << 2,
    P_SEED      = 1u << 3,
    P_THINK     = 1u << 4,   /* send no thinking config at all          */
    P_EFFORT    = 1u << 5,
    P_NO_OFF    = 1u << 6,   /* thinking can't be disabled: Off = omit  */
    P_LEGACY    = 1u << 7,   /* Anthropic: budget_tokens, not adaptive  */
    P_MCT       = 1u << 8,   /* OpenAI: max_completion_tokens           */
    P_NODISPLAY = 1u << 9,   /* Anthropic: no thinking.display          */
    P_WEBSRCH   = 1u << 10,  /* web search refused: send no search tool */
    S_ADAPTIVE  = 1u << 16,  /* sent-only markers for the classifier    */
    S_DISABLED  = 1u << 17
};
#define Q_MASK 0xffffu

enum { THINK_DEFAULT = 0, THINK_ON, THINK_OFF };

static const char *const EFFORTS[] = {
    NULL, "low", "medium", "high", "xhigh", "max"
};

typedef struct {
    gboolean    use_temp, use_topp, use_maxtok, use_seed;
    double      temp, top_p;
    int         max_tokens;
    int         max_cap;    /* model's output limit, 0 = unknown */
    gint64      seed;
    int         think;      /* THINK_*                         */
    const char *effort;     /* NULL = model default (omitted); static */
    guint       quirks;     /* P_* bits never to send/how to send */
    gboolean    web_search; /* already checked against web_search_state */
    char        keep_alive[24];   /* Ollama: "30m", "-1", "" = server default */
    int         num_ctx;    /* Ollama: >0 fixed, 0 = server default, -1 = auto */
    int         ctx_floor;  /* auto: what this model already ran with */
    int         ctx_max;    /* auto: the model's trained limit; 0 unknown,
                             * -1 looked up and not found */
} GenParams;

/* o1/o3/o4… and gpt-5 refuse "max_tokens" and custom sampling */
static gboolean openai_reasoner(const char *m)
{
    return m && ((m[0] == 'o' && g_ascii_isdigit(m[1])) ||
                 g_str_has_prefix(m, "gpt-5"));
}

/* ---- web search: what each provider can actually do ---------------- */

/* /chat/completions accepts web_search_options only on OpenAI's search
 * models (gpt-5-search-api and the retired *-search-preview pair); a
 * regular model answers HTTP 400 "Unknown parameter". The Responses API
 * has the general web_search tool, which this client does not speak. */
static gboolean openai_search_model(const char *m)
{
    return m && strstr(m, "search") != NULL;
}

typedef enum {
    WEB_OK = 0,        /* the request can carry a search tool          */
    WEB_NEEDS_KEY,     /* Ollama: no ollama.com key for the search API */
    WEB_MODEL,         /* this model has no way to search             */
    WEB_LEARNED        /* the API refused the tool for this model      */
} WebState;

static WebState web_search_state(ProvId id, const char *model,
                                 const char *key, guint quirks)
{
    if (quirks & P_WEBSRCH)
        return WEB_LEARNED;
    switch (id) {
    case PROV_OPENAI:
        return openai_search_model(model) ? WEB_OK : WEB_MODEL;
    case PROV_OLLAMA:
        /* the tools are useless without a key to run them with */
        return (key && *key) ? WEB_OK : WEB_NEEDS_KEY;
    default:
        return WEB_OK;
    }
}

/* one function declaration for Ollama, which takes a single string */
static JsonObject *tool_decl(const char *name, const char *desc,
                             const char *arg, const char *arg_desc)
{
    JsonObject *t = json_object_new(), *fn = json_object_new();
    JsonObject *params = json_object_new(), *props = json_object_new();
    JsonObject *a = json_object_new();
    JsonArray *req = json_array_new();

    json_object_set_string_member(a, "type", "string");
    json_object_set_string_member(a, "description", arg_desc);
    json_object_set_object_member(props, arg, a);
    json_object_set_string_member(params, "type", "object");
    json_object_set_object_member(params, "properties", props);
    json_array_add_string_element(req, arg);
    json_object_set_array_member(params, "required", req);
    json_object_set_string_member(fn, "name", name);
    json_object_set_string_member(fn, "description", desc);
    json_object_set_object_member(fn, "parameters", params);
    json_object_set_string_member(t, "type", "function");
    json_object_set_object_member(t, "function", fn);
    return t;
}

static JsonArray *ollama_search_tools(void)
{
    JsonArray *tools = json_array_new();

    json_array_add_object_element(tools, tool_decl("web_search",
        "Search the web for current information. Returns a title, a URL "
        "and an extract for each result.",
        "query", "What to search for. A few precise words work best."));
    json_array_add_object_element(tools, tool_decl("web_fetch",
        "Fetch the text of one web page by its URL.",
        "url", "The absolute URL of the page to read."));
    return tools;
}

/* known restrictions, so the first request already goes through;
 * anything else is learned from the API's own 400 messages */
static guint builtin_quirks(ProvId id, const char *model)
{
    if (!model)
        return 0;
    if (id == PROV_ANTHROPIC &&
        (g_str_has_prefix(model, "claude-fable") ||
         g_str_has_prefix(model, "claude-mythos")))
        return P_TEMP | P_TOPP | P_NO_OFF;    /* sampling removed, thinking always on */
    if (id == PROV_OPENAI && openai_reasoner(model))
        return P_TEMP | P_TOPP | P_SEED | P_MCT;
    return 0;
}

/* known output-token ceilings (0 = unknown, let the API tell us) */
static guint builtin_cap(ProvId id, const char *model)
{
    if (!model)
        return 0;
    if (id == PROV_ANTHROPIC) {
        if (g_str_has_prefix(model, "claude-3-5-"))
            return 8192;
        if (g_str_has_prefix(model, "claude-3-7"))
            return 64000;
        if (g_str_has_prefix(model, "claude-3-"))
            return 4096;
        if (g_str_has_prefix(model, "claude-opus-4-") &&
            model[14] && strchr("012", model[14]))      /* 4, 4.1 */
            return 32000;
    } else if (id == PROV_OPENAI) {
        if (g_str_has_prefix(model, "gpt-4o"))
            return 16384;
        if (g_str_has_prefix(model, "gpt-4-") || !strcmp(model, "gpt-4") ||
            g_str_has_prefix(model, "gpt-3.5"))
            return 4096;
    }
    return 0;
}

/* Which of the parameters we sent does this error message complain
 * about? Returns only bits not already in `quirks`. */
static guint classify_rejection(ProvId id, const char *msg, guint sent,
                                guint quirks)
{
    char *m = g_ascii_strdown(msg ? msg : "", -1);
    guint add = 0;

    if ((sent & P_TOPP) &&
        (strstr(m, "top_p") || strstr(m, "topp") || strstr(m, "top-p")))
        add |= P_TOPP;
    /* "temperature and top_p cannot both be specified": top_p is enough */
    if ((sent & P_TEMP) && strstr(m, "temperature") &&
        !((add & P_TOPP) && strstr(m, "both")))
        add |= P_TEMP;
    if ((sent & P_SEED) && strstr(m, "seed"))
        add |= P_SEED;
    if ((sent & P_EFFORT) && strstr(m, "effort"))
        add |= P_EFFORT;
    if ((sent & P_WEBSRCH) &&
        (strstr(m, "web_search") || strstr(m, "web search") ||
         strstr(m, "google_search") || strstr(m, "websearch") ||
         strstr(m, "search tool") || strstr(m, "tools")))
        add |= P_WEBSRCH;
    if ((sent & P_MAXTOK) && id != PROV_ANTHROPIC) {    /* required there */
        if (id == PROV_OPENAI && !(quirks & P_MCT) &&
            strstr(m, "max_completion_tokens"))
            add |= P_MCT;
        else if (strstr(m, "max_tokens") || strstr(m, "max_completion_tokens") ||
                 strstr(m, "maxoutputtokens") || strstr(m, "num_predict"))
            add |= P_MAXTOK;
    }
    if (sent & P_THINK) {
        if ((sent & S_DISABLED) &&
            (strstr(m, "disabled") || strstr(m, "budget 0") ||
             strstr(m, "thinking mode") || strstr(m, "cannot be disabled")))
            add |= P_NO_OFF;
        else if ((sent & S_ADAPTIVE) && strstr(m, "display"))
            add |= P_NODISPLAY;
        else if ((sent & S_ADAPTIVE) &&
                 (strstr(m, "adaptive") || strstr(m, "'enabled'")))
            add |= P_LEGACY;
        else if (strstr(m, "think") || strstr(m, "budget"))
            add |= P_THINK;
    }
    g_free(m);
    return add & ~quirks & Q_MASK;
}

/* "max_tokens: 64000 > 8192, which is the maximum allowed…" or
 * "This model supports at most 16384 completion tokens" -> 8192/16384.
 * The limit is the largest stand-alone number below what we sent;
 * digits glued to '-', '.', '_' or letters (model names, dates) are
 * ignored. 0 when the message is not a "too large" complaint. */
static int rejection_cap(const char *msg, int sent_max)
{
    char *m = g_ascii_strdown(msg ? msg : "", -1);
    const char *p;
    long best = 0;

    if (sent_max <= 0 ||
        !(strstr(m, "max_tokens") || strstr(m, "max_completion_tokens") ||
          strstr(m, "max_output_tokens") || strstr(m, "maxoutputtokens") ||
          strstr(m, "output tokens") || strstr(m, "completion tokens")) ||
        !(strchr(m, '>') || strstr(m, "too large") || strstr(m, "maximum") ||
          strstr(m, "at most") || strstr(m, "exceed") ||
          strstr(m, "less than") || strstr(m, "<="))) {
        g_free(m);
        return 0;
    }
    for (p = m; *p; ) {
        const char *q;

        if (!g_ascii_isdigit(*p)) {
            p++;
            continue;
        }
        q = p;
        while (g_ascii_isdigit(*q))
            q++;
        if (!(p > m && (g_ascii_isalnum(p[-1]) || strchr("-._", p[-1]))) &&
            !(*q && (g_ascii_isalnum(*q) || strchr("-._", *q)))) {
            long v = strtol(p, NULL, 10);

            if (v >= 256 && v < sent_max && v > best)
                best = v;
        }
        p = q;
    }
    g_free(m);
    return (int)best;
}

/* Rough size of a conversation in tokens: 3 bytes a token, which errs on
 * the large side (English prose is nearer 4), and 1500 per image. */
static gint64 hist_tokens(GPtrArray *hist)
{
    gint64 bytes = 0, images = 0;
    guint i;

    for (i = 0; hist && i < hist->len; i++) {
        Msg *m = g_ptr_array_index(hist, i);

        bytes += 16 + (m->text ? strlen(m->text) : 0) +
                 (m->tool_calls ? strlen(m->tool_calls) : 0);
        if (m->images)
            images += m->images->len;
    }
    return bytes / 3 + images * 1500;
}

/* the num_ctx to send (0: none); *need gets the estimated requirement */
static int ollama_ctx(const GenParams *gp, GPtrArray *hist, gboolean web_on,
                      gint64 *need)
{
    gint64 n = hist_tokens(hist) +
               ((gp->use_maxtok && gp->max_tokens > 0) ? gp->max_tokens
                                                       : OLLAMA_CTX_REPLY);
    gint64 ctx;

    if (need)
        *need = n;
    if (gp->num_ctx >= 0) {                /* fixed, or the server's own */
        ctx = gp->num_ctx;
        if (web_on)                        /* search results are long */
            ctx = MAX(ctx, OLLAMA_SEARCH_NUM_CTX);
        return (int)ctx;
    }
    ctx = (n + OLLAMA_CTX_STEP - 1) / OLLAMA_CTX_STEP * OLLAMA_CTX_STEP;
    ctx = MAX(ctx, gp->ctx_floor);
    if (web_on)
        ctx = MAX(ctx, OLLAMA_SEARCH_NUM_CTX);
    if (gp->ctx_max > 0)
        ctx = MIN(ctx, gp->ctx_max);
    return (int)ctx;
}

static ProvRequest *prov_build_request(ProvId id, const char *host,
                                       const char *model, const char *key,
                                       gboolean stream, const GenParams *gp,
                                       GPtrArray *hist)
{
    ProvRequest *r = g_new0(ProvRequest, 1);
    JsonObject *root = json_object_new();
    JsonNode *node;
    GString *system = g_string_new(NULL);
    char **h = NULL;
    char *base = strip_host(host, prov_get(id)->default_host);
    const guint q = gp->quirks;
    const int cap = gp->max_cap;
    const int maxreq = (cap > 0 && gp->max_tokens > cap) ? cap : gp->max_tokens;
    const gboolean temp_on = gp->use_temp && !(q & P_TEMP) && gp->temp >= 0.0;
    const gboolean topp_on = gp->use_topp && !(q & P_TOPP) &&
                             gp->top_p > 0.0 && gp->top_p <= 1.0;
    const gboolean max_on  = gp->use_maxtok && !(q & P_MAXTOK) && maxreq > 0;
    const gboolean seed_on = gp->use_seed && !(q & P_SEED) && gp->seed >= 0;
    const char *effort = (q & P_EFFORT) ? NULL : gp->effort;
    const gboolean web_on = gp->web_search && !(q & P_WEBSRCH);
    const int think = (q & P_THINK) ? THINK_DEFAULT
                    : (gp->think == THINK_OFF && (q & P_NO_OFF)) ? THINK_DEFAULT
                    : gp->think;
    guint sent = 0;

    if (!model || !*model)
        model = prov_get(id)->default_model;
    header_add(&h, "Content-Type: application/json");
    header_add(&h, "Expect:");           /* skip 100-continue pauses */

    switch (id) {
    case PROV_OPENAI:
        if (key && *key)                  /* LM Studio/llama.cpp run keyless */
            header_add(&h, "Authorization: Bearer %s", key);
        r->url = g_strdup_printf("%s/chat/completions", base);
        json_object_set_string_member(root, "model", model);
        json_object_set_array_member(root, "messages", openai_messages(hist));
        json_object_set_boolean_member(root, "stream", stream);
        if (max_on) {
            json_object_set_int_member(root,
                (q & P_MCT) ? "max_completion_tokens" : "max_tokens", maxreq);
            sent |= P_MAXTOK;
            r->max_sent = maxreq;
        }
        if (temp_on) {
            json_object_set_double_member(root, "temperature", gp->temp);
            sent |= P_TEMP;
        }
        if (topp_on) {
            json_object_set_double_member(root, "top_p", gp->top_p);
            sent |= P_TOPP;
        }
        if (seed_on) {
            json_object_set_int_member(root, "seed", gp->seed);
            sent |= P_SEED;
        }
        if (effort) {                     /* OpenAI tops out at "high" */
            json_object_set_string_member(root, "reasoning_effort",
                (!strcmp(effort, "xhigh") || !strcmp(effort, "max"))
                    ? "high" : effort);
            sent |= P_EFFORT;
        }
        /* Only the search models take this; gen_params() has already
         * checked the name, so reaching here means it is one. They
         * always search, so there is no "if needed" to configure. */
        if (web_on) {
            json_object_set_object_member(root, "web_search_options",
                                          json_object_new());
            sent |= P_WEBSRCH;
        }
        if (stream && strstr(base, "openai.com")) {
            JsonObject *so = json_object_new();
            json_object_set_boolean_member(so, "include_usage", TRUE);
            json_object_set_object_member(root, "stream_options", so);
        }
        break;

    case PROV_ANTHROPIC: {
        /* max_tokens is mandatory; thinking counts against it */
        int maxtok = max_on ? maxreq
                   : (think == THINK_ON ? ANTHROPIC_MAX_DEFAULT_THINK
                                        : ANTHROPIC_MAX_DEFAULT);

        if (cap > 0 && maxtok > cap)
            maxtok = cap;
        if (!stream && maxtok > ANTHROPIC_MAX_NONSTREAM)
            maxtok = ANTHROPIC_MAX_NONSTREAM;   /* API rule: long jobs must stream */
        if (key && *key)
            header_add(&h, "x-api-key: %s", key);
        header_add(&h, "anthropic-version: 2023-06-01");
        r->url = g_strdup_printf("%s/messages", base);
        json_object_set_string_member(root, "model", model);
        json_object_set_array_member(root, "messages",
                                     anthropic_messages(hist, system));
        if (system->len)
            json_object_set_string_member(root, "system", system->str);
        if (max_on)
            sent |= P_MAXTOK;
        if (think == THINK_ON) {
            JsonObject *th = json_object_new();

            if (q & P_LEGACY) {           /* pre-4.6 models: fixed budget */
                int budget = MAX(1024, MIN(maxtok / 2, 8192));

                if (maxtok <= budget)
                    maxtok = budget + 4096;
                json_object_set_string_member(th, "type", "enabled");
                json_object_set_int_member(th, "budget_tokens", budget);
            } else {                      /* current models: adaptive */
                json_object_set_string_member(th, "type", "adaptive");
                if (!(q & P_NODISPLAY))
                    json_object_set_string_member(th, "display", "summarized");
                sent |= S_ADAPTIVE;
            }
            json_object_set_object_member(root, "thinking", th);
            sent |= P_THINK;
        } else if (think == THINK_OFF) {
            JsonObject *th = json_object_new();

            json_object_set_string_member(th, "type", "disabled");
            json_object_set_object_member(root, "thinking", th);
            sent |= P_THINK | S_DISABLED;
        }
        json_object_set_int_member(root, "max_tokens", maxtok);
        r->max_sent = maxtok;
        json_object_set_boolean_member(root, "stream", stream);
        /* no sampling with thinking on; and one of temperature / top_p,
         * since Claude 4.5 and later reject the two together */
        if (think != THINK_ON) {
            if (temp_on) {
                json_object_set_double_member(root, "temperature",
                                              CLAMP(gp->temp, 0.0, 1.0));
                sent |= P_TEMP;
            } else if (topp_on) {
                json_object_set_double_member(root, "top_p", gp->top_p);
                sent |= P_TOPP;
            }
        }
        if (effort) {
            JsonObject *oc = json_object_new();

            json_object_set_string_member(oc, "effort", effort);
            json_object_set_object_member(root, "output_config", oc);
            sent |= P_EFFORT;
        }
        /* server tool: Anthropic runs the searches inside this one
         * request and cites them. It needs web search enabled for the
         * organisation in the Console, otherwise the API says so. */
        if (web_on) {
            JsonArray *tools = json_array_new();
            JsonObject *t = json_object_new();

            json_object_set_string_member(t, "type", ANTHROPIC_SEARCH_TOOL);
            json_object_set_string_member(t, "name", "web_search");
            json_object_set_int_member(t, "max_uses",
                                       ANTHROPIC_SEARCH_MAX_USES);
            json_array_add_object_element(tools, t);
            json_object_set_array_member(root, "tools", tools);
            sent |= P_WEBSRCH;
        }
        break;
    }

    case PROV_GOOGLE: {
        /* thinkingConfig exists on 2.5 / 3.x model names only */
        gboolean tcfg = strstr(model, "2.5") || strstr(model, "-3");
        JsonObject *gc = json_object_new();

        if (key && *key)
            header_add(&h, "x-goog-api-key: %s", key);
        r->url = g_strdup_printf("%s/models/%s:%s%s", base, model,
                                 stream ? "streamGenerateContent"
                                        : "generateContent",
                                 stream ? "?alt=sse" : "");
        json_object_set_array_member(root, "contents",
                                     gemini_contents(hist, system));
        if (system->len) {
            JsonObject *si = json_object_new();
            JsonArray *parts = json_array_new();
            JsonObject *p = json_object_new();

            json_object_set_string_member(p, "text", system->str);
            json_array_add_object_element(parts, p);
            json_object_set_array_member(si, "parts", parts);
            json_object_set_object_member(root, "systemInstruction", si);
        }
        if (temp_on) {
            json_object_set_double_member(gc, "temperature", gp->temp);
            sent |= P_TEMP;
        }
        if (topp_on) {
            json_object_set_double_member(gc, "topP", gp->top_p);
            sent |= P_TOPP;
        }
        if (max_on) {
            json_object_set_int_member(gc, "maxOutputTokens", maxreq);
            sent |= P_MAXTOK;
            r->max_sent = maxreq;
        }
        if (seed_on) {
            json_object_set_int_member(gc, "seed", gp->seed);
            sent |= P_SEED;
        }
        /* Pro models cannot switch thinking off (budget 0 -> HTTP 400);
         * only Flash / Flash-Lite accept it. */
        if (tcfg && (think == THINK_ON ||
                     (think == THINK_OFF && strstr(model, "flash")))) {
            JsonObject *tc = json_object_new();

            json_object_set_int_member(tc, "thinkingBudget",
                                       think == THINK_ON ? -1 : 0);
            if (think == THINK_ON)
                json_object_set_boolean_member(tc, "includeThoughts", TRUE);
            json_object_set_object_member(gc, "thinkingConfig", tc);
            sent |= P_THINK | (think == THINK_OFF ? S_DISABLED : 0);
        }
        json_object_set_object_member(root, "generationConfig", gc);
        /* grounding with Google Search: a top-level tool, run by Google
         * inside this request, with the sources in groundingMetadata.
         * url_context is deliberately left out — a model that does not
         * have it would fail the whole turn. */
        if (web_on) {
            JsonArray *tools = json_array_new();
            JsonObject *t = json_object_new();

            json_object_set_object_member(t, "google_search",
                                          json_object_new());
            json_array_add_object_element(tools, t);
            json_object_set_array_member(root, "tools", tools);
            sent |= P_WEBSRCH;
        }
        break;
    }

    default: {                           /* Ollama, canonical format */
        JsonObject *opt = json_object_new();

        r->url = g_strdup_printf("%s/api/chat", base);
        json_object_set_string_member(root, "model", model);
        json_object_set_array_member(root, "messages",
                                     ollama_messages(hist, web_on));
        json_object_set_boolean_member(root, "stream", stream);
        if (gp->keep_alive[0]) {         /* a bare number means seconds */
            char *end = NULL;
            gint64 secs = g_ascii_strtoll(gp->keep_alive, &end, 10);

            if (end != gp->keep_alive && !*end)
                json_object_set_int_member(root, "keep_alive", secs);
            else
                json_object_set_string_member(root, "keep_alive",
                                              gp->keep_alive);
        }
        if (think != THINK_DEFAULT) {
            json_object_set_boolean_member(root, "think", think == THINK_ON);
            sent |= P_THINK | (think == THINK_OFF ? S_DISABLED : 0);
        }
        if (temp_on) {
            json_object_set_double_member(opt, "temperature", gp->temp);
            sent |= P_TEMP;
        }
        if (topp_on) {
            json_object_set_double_member(opt, "top_p", gp->top_p);
            sent |= P_TOPP;
        }
        if (max_on) {
            json_object_set_int_member(opt, "num_predict", maxreq);
            sent |= P_MAXTOK;
            r->max_sent = maxreq;
        }
        if (seed_on) {
            json_object_set_int_member(opt, "seed", gp->seed);
            sent |= P_SEED;
        }
        /* the context: see OLLAMA_CTX_STEP. Search results run to
         * thousands of tokens, so searching turns get at least
         * OLLAMA_SEARCH_NUM_CTX. */
        r->num_ctx = ollama_ctx(gp, hist, web_on, &r->ctx_need);
        if (r->num_ctx > 0)
            json_object_set_int_member(opt, "num_ctx", r->num_ctx);
        /* Ollama executes nothing: these are declarations, and the
         * calls come back in message.tool_calls for this client to run. */
        if (web_on) {
            json_object_set_array_member(root, "tools",
                                         ollama_search_tools());
            sent |= P_WEBSRCH;
        }
        json_object_set_object_member(root, "options", opt);
        break;
    }
    }

    node = json_node_new(JSON_NODE_OBJECT);
    json_node_take_object(node, root);
    r->body = j_ser(node);
    json_node_unref(node);
    r->headers = h;
    r->sent = sent;
    g_string_free(system, TRUE);
    g_free(base);
    return r;
}

/* ================================================================== */
/*  reply parsing (stream + whole body)                               */
/* ================================================================== */

typedef struct {
    ProvId      id;
    gint64      in_tok, out_tok;
    gboolean    truncated;      /* stopped by the output-token limit */
    char       *error;
    char       *tool_calls;     /* Ollama: serialised message.tool_calls */
    JsonParser *jp;             /* reused for every streamed line */
} ProvParser;

/* The parser's own JsonParser is reused line by line, so nothing inside
 * its tree may be kept: tool calls are serialised out at once. */
static char *array_to_string(JsonArray *a)
{
    JsonNode *n = json_node_new(JSON_NODE_ARRAY);
    char *s;

    json_node_set_array(n, a);          /* takes a reference */
    s = j_ser(n);
    json_node_unref(n);
    return s;
}

static ProvParser *prov_parser_new(ProvId id)
{
    ProvParser *p = g_new0(ProvParser, 1);

    p->id = id;
    p->in_tok = p->out_tok = -1;
    p->jp = json_parser_new();
    return p;
}

static void prov_parser_free(ProvParser *p)
{
    if (!p)
        return;
    g_object_unref(p->jp);
    g_free(p->error);
    g_free(p->tool_calls);
    g_free(p);
}

static const char *prov_parser_error(const ProvParser *p)
{
    return p ? p->error : NULL;
}

/* transfers the serialised tool calls to the caller */
static char *prov_parser_take_tool_calls(ProvParser *p)
{
    char *s = p ? p->tool_calls : NULL;

    if (p)
        p->tool_calls = NULL;
    return s;
}

static gboolean prov_parser_truncated(const ProvParser *p)
{
    return p ? p->truncated : FALSE;
}

static void prov_parser_usage(const ProvParser *p, gint64 *in_tok, gint64 *out_tok)
{
    if (in_tok)
        *in_tok = p ? p->in_tok : -1;
    if (out_tok)
        *out_tok = p ? p->out_tok : -1;
}

/* Gemini: text vs. thought is decided per part by the "thought" flag */
static void gemini_collect(JsonObject *o, GString *text, GString *think,
                           gboolean *trunc)
{
    JsonArray *cand = j_arr(o, "candidates");

    if (cand && json_array_get_length(cand) > 0) {
        JsonObject *c0 = json_array_get_object_element(cand, 0);
        JsonArray *parts = j_arr(j_obj(c0, "content"), "parts");
        const char *fr = j_str(c0, "finishReason");
        guint k;

        if (fr && trunc && !strcmp(fr, "MAX_TOKENS"))
            *trunc = TRUE;
        if (parts)
            for (k = 0; k < json_array_get_length(parts); k++) {
                JsonObject *pt = json_array_get_object_element(parts, k);
                const char *t = j_str(pt, "text");

                if (!t || !*t)
                    continue;
                if (j_bool(pt, "thought")) {
                    if (think)
                        g_string_append(think, t);
                } else if (text) {
                    g_string_append(text, t);
                }
            }
    }
}

/* Feed one line (NDJSON line or SSE "data:" line). */
static gboolean prov_parser_feed(ProvParser *p, const char *line,
                                 GString *text, GString *think)
{
    const char *s = line ? line : "";
    JsonParser *jp;
    JsonNode *rn;
    JsonObject *o;
    char *e;

    while (*s == ' ' || *s == '\t' || *s == '\r')
        s++;
    if (!*s)
        return TRUE;

    if (p->id != PROV_OLLAMA) {
        if (*s == ':')
            return TRUE;                    /* SSE keep-alive    */
        if (!g_str_has_prefix(s, "data:"))
            return TRUE;                    /* "event:" lines   */
        s += 5;
        while (*s == ' ')
            s++;
        if (!*s)
            return TRUE;
        if (!strcmp(s, "[DONE]"))
            return TRUE;                    /* OpenAI terminator */
    }

    jp = p->jp;
    if (!json_parser_load_from_data(jp, s, -1, NULL))
        return TRUE;                       /* tolerate noise */
    rn = json_parser_get_root(jp);
    if (!rn || !JSON_NODE_HOLDS_OBJECT(rn))
        return TRUE;
    o = json_node_get_object(rn);

    e = err_text(o);
    if (e) {
        g_free(p->error);
        p->error = e;
        return FALSE;
    }

    switch (p->id) {
    case PROV_OPENAI: {
        JsonArray *ch = j_arr(o, "choices");
        JsonObject *u = j_obj(o, "usage");

        if (ch && json_array_get_length(ch) > 0) {
            JsonObject *c0 = json_array_get_object_element(ch, 0);
            JsonObject *d = j_obj(c0, "delta");
            const char *t = j_str(d, "content");
            const char *r = j_str(d, "reasoning_content");
            const char *fr = j_str(c0, "finish_reason");

            if (!r)
                r = j_str(d, "reasoning");   /* OpenRouter/DeepSeek */
            if (t && *t && text)
                g_string_append(text, t);
            if (r && *r && think)
                g_string_append(think, r);
            if (fr && !strcmp(fr, "length"))
                p->truncated = TRUE;
        }
        if (u) {
            p->in_tok  = j_int(u, "prompt_tokens", p->in_tok);
            p->out_tok = j_int(u, "completion_tokens", p->out_tok);
        }
        break;
    }
    case PROV_ANTHROPIC: {
        const char *type = j_str(o, "type");

        if (type && !strcmp(type, "message_start")) {
            JsonObject *u = j_obj(j_obj(o, "message"), "usage");
            p->in_tok = j_int(u, "input_tokens", p->in_tok);
        } else if (type && !strcmp(type, "content_block_delta")) {
            JsonObject *d = j_obj(o, "delta");
            const char *dt = j_str(d, "type");

            if (dt && !strcmp(dt, "text_delta")) {
                const char *t = j_str(d, "text");
                if (t && text)
                    g_string_append(text, t);
            } else if (dt && !strcmp(dt, "thinking_delta")) {
                const char *t = j_str(d, "thinking");
                if (t && think)
                    g_string_append(think, t);
            }
        } else if (type && !strcmp(type, "message_delta")) {
            JsonObject *u = j_obj(o, "usage");
            const char *sr = j_str(j_obj(o, "delta"), "stop_reason");

            p->out_tok = j_int(u, "output_tokens", p->out_tok);
            /* pause_turn: a long server-tool run (web search) was cut at
             * a safe point and the turn is meant to be resumed, which is
             * what the auto-continue path already does. */
            if (sr && (!strcmp(sr, "max_tokens") ||
                       !strcmp(sr, "pause_turn")))
                p->truncated = TRUE;
        }
        break;
    }
    case PROV_GOOGLE: {
        JsonObject *um = j_obj(o, "usageMetadata");

        gemini_collect(o, text, think, &p->truncated);
        if (!j_arr(o, "candidates")) {
            const char *br = j_str(j_obj(o, "promptFeedback"), "blockReason");
            if (br) {
                g_free(p->error);
                p->error = g_strdup_printf("request blocked: %s", br);
                return FALSE;
            }
        }
        if (um) {
            p->in_tok  = j_int(um, "promptTokenCount", p->in_tok);
            p->out_tok = j_int(um, "candidatesTokenCount", p->out_tok);
        }
        break;
    }
    default: {                              /* Ollama NDJSON */
        const char *resp = j_str(o, "response");
        JsonObject *m = j_obj(o, "message");

        if (resp && *resp && text)
            g_string_append(text, resp);
        if (m) {
            const char *t  = j_str(m, "content");
            const char *th = j_str(m, "thinking");
            JsonArray *tc  = j_arr(m, "tool_calls");

            if (t && *t && text)
                g_string_append(text, t);
            if (th && *th && think)
                g_string_append(think, th);
            if (tc && json_array_get_length(tc) > 0) {
                g_free(p->tool_calls);      /* a later chunk wins */
                p->tool_calls = array_to_string(tc);
            }
        }
        if (j_bool(o, "done")) {
            const char *dr = j_str(o, "done_reason");

            p->in_tok  = j_int(o, "prompt_eval_count", p->in_tok);
            p->out_tok = j_int(o, "eval_count", p->out_tok);
            if (dr && !strcmp(dr, "length"))
                p->truncated = TRUE;
        }
        break;
    }
    }
    return TRUE;
}

/* whole-body parse for stream = FALSE */
static gboolean prov_parse_body(ProvId id, const char *body, gsize len,
                                GString *text, GString *think,
                                gint64 *in_tok, gint64 *out_tok,
                                gboolean *truncated, char **tool_calls,
                                char **error)
{
    JsonParser *jp;
    JsonNode *rn;
    JsonObject *o;
    char *e;

    if (in_tok)
        *in_tok = -1;
    if (out_tok)
        *out_tok = -1;
    if (truncated)
        *truncated = FALSE;
    if (tool_calls)
        *tool_calls = NULL;

    jp = json_parser_new();
    if (!json_parser_load_from_data(jp, body ? body : "", (gssize)len, NULL)) {
        g_object_unref(jp);
        if (error)
            *error = g_strdup("invalid JSON in response body");
        return FALSE;
    }
    rn = json_parser_get_root(jp);
    if (!rn || !JSON_NODE_HOLDS_OBJECT(rn)) {
        g_object_unref(jp);
        if (error)
            *error = g_strdup("unexpected response shape");
        return FALSE;
    }
    o = json_node_get_object(rn);

    e = err_text(o);
    if (e) {
        g_object_unref(jp);
        if (error)
            *error = e;
        else
            g_free(e);
        return FALSE;
    }

    switch (id) {
    case PROV_OPENAI: {
        JsonArray *ch = j_arr(o, "choices");
        JsonObject *c0 = NULL, *m = NULL, *u = j_obj(o, "usage");
        const char *t, *r, *fr;

        if (ch && json_array_get_length(ch) > 0) {
            c0 = json_array_get_object_element(ch, 0);
            m = j_obj(c0, "message");
        }
        t = j_str(m, "content");
        r = j_str(m, "reasoning_content");
        if (!r)
            r = j_str(m, "reasoning");
        fr = j_str(c0, "finish_reason");
        if (t && text)
            g_string_append(text, t);
        if (r && think)
            g_string_append(think, r);
        if (fr && truncated && !strcmp(fr, "length"))
            *truncated = TRUE;
        if (u) {
            if (in_tok)
                *in_tok = j_int(u, "prompt_tokens", -1);
            if (out_tok)
                *out_tok = j_int(u, "completion_tokens", -1);
        }
        break;
    }
    case PROV_ANTHROPIC: {
        JsonArray *c = j_arr(o, "content");
        JsonObject *u = j_obj(o, "usage");
        const char *sr = j_str(o, "stop_reason");
        guint k;

        if (c)
            for (k = 0; k < json_array_get_length(c); k++) {
                JsonObject *b = json_array_get_object_element(c, k);
                const char *ty = j_str(b, "type");

                if (ty && !strcmp(ty, "text")) {
                    const char *t = j_str(b, "text");
                    if (t && text)
                        g_string_append(text, t);
                } else if (ty && !strcmp(ty, "thinking")) {
                    const char *t = j_str(b, "thinking");
                    if (t && think)
                        g_string_append(think, t);
                }
            }
        if (sr && truncated && (!strcmp(sr, "max_tokens") ||
                                !strcmp(sr, "pause_turn")))
            *truncated = TRUE;
        if (u) {
            if (in_tok)
                *in_tok = j_int(u, "input_tokens", -1);
            if (out_tok)
                *out_tok = j_int(u, "output_tokens", -1);
        }
        break;
    }
    case PROV_GOOGLE: {
        JsonObject *um = j_obj(o, "usageMetadata");
        JsonObject *pf = j_obj(o, "promptFeedback");
        const char *br = pf ? j_str(pf, "blockReason") : NULL;

        gemini_collect(o, text, think, truncated);
        if (br) {
            g_object_unref(jp);
            if (error)
                *error = g_strdup_printf("request blocked: %s", br);
            return FALSE;
        }
        if (um) {
            if (in_tok)
                *in_tok = j_int(um, "promptTokenCount", -1);
            if (out_tok)
                *out_tok = j_int(um, "candidatesTokenCount", -1);
        }
        break;
    }
    default: {                              /* Ollama */
        const char *resp = j_str(o, "response");
        const char *dr = j_str(o, "done_reason");
        JsonObject *m = j_obj(o, "message");

        if (resp && text)
            g_string_append(text, resp);
        if (m) {
            const char *t  = j_str(m, "content");
            const char *th = j_str(m, "thinking");
            JsonArray *tc  = j_arr(m, "tool_calls");

            if (t && text)
                g_string_append(text, t);
            if (th && think)
                g_string_append(think, th);
            if (tc && json_array_get_length(tc) > 0 && tool_calls)
                *tool_calls = array_to_string(tc);
        }
        if (dr && truncated && !strcmp(dr, "length"))
            *truncated = TRUE;
        if (in_tok)
            *in_tok = j_int(o, "prompt_eval_count", -1);
        if (out_tok)
            *out_tok = j_int(o, "eval_count", -1);
        break;
    }
    }
    g_object_unref(jp);
    return TRUE;
}

/* pull a {"error":…} out of an HTTP error body */
static char *body_error(const char *body, gsize len)
{
    JsonParser *p = json_parser_new();
    char *msg = NULL;

    if (json_parser_load_from_data(p, body ? body : "", (gssize)len, NULL)) {
        JsonNode *rn = json_parser_get_root(p);

        if (rn && JSON_NODE_HOLDS_OBJECT(rn))
            msg = err_text(json_node_get_object(rn));
    }
    g_object_unref(p);
    return msg;
}

/* ================================================================== */
/*  model inventory                                                   */
/* ================================================================== */

typedef struct {
    char  *url;
    char **headers;
} ProvListReq;

static void prov_list_req_free(ProvListReq *r)
{
    char **h;

    if (!r)
        return;
    if (r->headers)
        for (h = r->headers; *h; h++)
            g_free(*h);
    g_free(r->headers);
    g_free(r->url);
    g_free(r);
}

static ProvListReq *prov_list_models(ProvId id, const char *host, const char *key)
{
    ProvListReq *r = g_new0(ProvListReq, 1);
    char **h = NULL;
    char *base = strip_host(host, prov_get(id)->default_host);

    header_add(&h, "Accept: application/json");
    switch (id) {
    case PROV_OPENAI:
        r->url = g_strdup_printf("%s/models", base);
        if (key && *key)
            header_add(&h, "Authorization: Bearer %s", key);
        break;
    case PROV_ANTHROPIC:
        r->url = g_strdup_printf("%s/models?limit=1000", base);
        if (key && *key)
            header_add(&h, "x-api-key: %s", key);
        header_add(&h, "anthropic-version: 2023-06-01");
        break;
    case PROV_GOOGLE:
        r->url = g_strdup_printf("%s/models?pageSize=1000", base);
        if (key && *key)
            header_add(&h, "x-goog-api-key: %s", key);
        break;
    default:
        r->url = g_strdup_printf("%s/api/tags", base);
        break;
    }
    r->headers = h;
    g_free(base);
    return r;
}

static gint cmp_str(gconstpointer a, gconstpointer b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static char **finish_models(GPtrArray *a)
{
    g_ptr_array_sort(a, cmp_str);
    g_ptr_array_add(a, NULL);
    return (char **)g_ptr_array_free(a, FALSE);   /* g_strfreev() it */
}

static char **prov_parse_models(ProvId id, const char *body, gsize len)
{
    GPtrArray *out = g_ptr_array_new_with_free_func(g_free);
    JsonParser *jp = json_parser_new();
    JsonNode *rn;
    JsonObject *o;
    JsonArray *arr = NULL;
    guint i, k;

    if (json_parser_load_from_data(jp, body ? body : "", (gssize)len, NULL)) {
        rn = json_parser_get_root(jp);
        if (rn && JSON_NODE_HOLDS_OBJECT(rn)) {
            o = json_node_get_object(rn);
            arr = j_arr(o, "models");
            if (!arr)
                arr = j_arr(o, "data");   /* openai / anthropic */
        }
    }
    if (arr)
        for (i = 0; i < json_array_get_length(arr); i++) {
            JsonObject *m = json_array_get_object_element(arr, i);
            const char *name = (id == PROV_OPENAI || id == PROV_ANTHROPIC)
                               ? j_str(m, "id") : j_str(m, "name");

            if (!name || !*name)
                continue;
            if (id == PROV_GOOGLE) {
                JsonArray *meth = j_arr(m, "supportedGenerationMethods");
                gboolean chat = FALSE;

                if (meth)
                    for (k = 0; k < json_array_get_length(meth); k++)
                        if (!g_strcmp0(json_array_get_string_element(meth, k),
                                    "generateContent")) {
                            chat = TRUE;
                            break;
                        }
                if (!chat)
                    continue;
                if (g_str_has_prefix(name, "models/"))
                    name += strlen("models/");
            }
            if (id == PROV_OPENAI) {      /* skip non-chat models */
                static const char *skip[] = {
                    "dall-e", "whisper", "tts", "embedding", "moderation",
                    "transcribe", "realtime", "audio", "image", NULL
                };
                const char **sp;
                gboolean bad = FALSE;

                for (sp = skip; *sp; sp++)
                    if (strstr(name, *sp)) {
                        bad = TRUE;
                        break;
                    }
                if (bad)
                    continue;
            }
            g_ptr_array_add(out, g_strdup(name));
        }
    g_object_unref(jp);
    return finish_models(out);
}

/* ================================================================== */
/*  external tools: run with a timeout, off the main loop             */
/* ================================================================== */

/* Nothing from here down to "application state" touches GTK: it runs on
 * worker threads (the attachment reader and the formula typesetter). */

static int iceil(double x)                 /* ceil() without libm */
{
    int i = (int)x;

    return ((double)i < x) ? i + 1 : i;
}

typedef struct {
    gboolean done;
    GBytes  *out, *err_out;
    GError  *err;
} RunState;

static void run_tool_done(GObject *src, GAsyncResult *res, gpointer ud)
{
    RunState *st = ud;

    g_subprocess_communicate_finish(G_SUBPROCESS(src), res, &st->out,
                                    &st->err_out, &st->err);
    st->done = TRUE;
}

static gboolean run_tool_timeout(gpointer ud)
{
    g_cancellable_cancel(G_CANCELLABLE(ud));
    return G_SOURCE_REMOVE;
}

static void run_tool_chain(GCancellable *outer, gpointer inner)
{
    (void)outer;
    g_cancellable_cancel(G_CANCELLABLE(inner));
}

/* a process group of its own, so a timeout also ends the helpers a tool
 * starts (LibreOffice's oosplash runs soffice.bin as a child) */
static void run_tool_setpgid(gpointer ud)
{
    (void)ud;
    setpgid(0, 0);
}

/* `s` as valid UTF-8 of at most `max` bytes, cut at a character and
 * marked with "…" when cut: for server messages shown in the window
 * (a printf "%.200s" can split a character, and a GTK label or text
 * buffer then refuses or mangles the string) */
static char *utf8_clip(const char *s, gsize max)
{
    char *v = g_utf8_make_valid(s ? s : "", -1);
    gsize n = strlen(v);

    if (n > max) {
        const char *cut = g_utf8_find_prev_char(v, v + max + 1);
        GString *g;

        while (cut && cut > v && (gsize)(cut - v) > max)
            cut = g_utf8_find_prev_char(v, cut);
        g = g_string_new_len(v, cut ? (gssize)(cut - v) : 0);
        g_string_append(g, "…");
        g_free(v);
        return g_string_free(g, FALSE);
    }
    return v;
}

/* the last few hundred bytes of a tool's stderr, for an error message */
static char *tool_stderr_tail(GBytes *b)
{
    gsize n = 0;
    const char *d = b ? g_bytes_get_data(b, &n) : NULL;
    char *s;

    if (!d || !n)
        return NULL;
    if (n > 300) {
        d += n - 300;
        n = 300;
    }
    s = g_utf8_make_valid(d, (gssize)n);
    g_strstrip(s);
    if (!*s) {
        g_free(s);
        return NULL;
    }
    return s;
}

/* Runs argv (PATH is searched) in `cwd` and waits for it, at most
 * `timeout_s` seconds; `outer` (may be NULL) aborts it from another
 * thread. stdout comes back in *out (may be NULL). Returns the exit
 * status, or -1 when the tool could not be started, timed out or was
 * cancelled. *why (may be NULL) is set whenever the result is not 0. */
static int run_tool(const char *const *argv, const char *cwd, guint timeout_s,
                    GCancellable *outer, GBytes **out, char **why)
{
    GSubprocessLauncher *l;
    GSubprocess *p;
    GMainContext *ctx;
    GCancellable *c;
    GSource *timer;
    RunState st = { 0 };
    GError *err = NULL;
    gulong hid = 0;
    char *msg = NULL;
    int rc = -1;

    if (out)
        *out = NULL;
    l = g_subprocess_launcher_new(G_SUBPROCESS_FLAGS_STDOUT_PIPE |
                                  G_SUBPROCESS_FLAGS_STDERR_PIPE);
    if (cwd)
        g_subprocess_launcher_set_cwd(l, cwd);
    g_subprocess_launcher_set_child_setup(l, run_tool_setpgid, NULL, NULL);
    p = g_subprocess_launcher_spawnv(l, argv, &err);
    g_object_unref(l);
    if (!p) {
        if (why)
            *why = g_strdup_printf("%s: %s", argv[0], err->message);
        g_error_free(err);
        return -1;
    }

    ctx = g_main_context_new();
    c = g_cancellable_new();
    g_main_context_push_thread_default(ctx);
    if (outer)
        hid = g_cancellable_connect(outer, G_CALLBACK(run_tool_chain), c, NULL);
    timer = g_timeout_source_new_seconds(timeout_s);
    g_source_set_callback(timer, run_tool_timeout, c, NULL);
    g_source_attach(timer, ctx);
    g_subprocess_communicate_async(p, NULL, c, run_tool_done, &st);
    while (!st.done)
        g_main_context_iteration(ctx, TRUE);
    g_source_destroy(timer);
    g_source_unref(timer);
    if (outer)
        g_cancellable_disconnect(outer, hid);

    if (st.err) {                          /* timed out, cancelled, I/O */
        const char *id = g_subprocess_get_identifier(p);

        if (id)
            kill(-(pid_t)atoi(id), SIGKILL);
        g_subprocess_force_exit(p);
        g_subprocess_wait(p, NULL, NULL);
        if (outer && g_cancellable_is_cancelled(outer))
            msg = g_strdup("cancelled");
        else if (g_error_matches(st.err, G_IO_ERROR, G_IO_ERROR_CANCELLED))
            msg = g_strdup_printf("%s timed out after %u s", argv[0], timeout_s);
        else
            msg = g_strdup_printf("%s: %s", argv[0], st.err->message);
        g_error_free(st.err);
    } else if (g_subprocess_get_if_exited(p)) {
        rc = g_subprocess_get_exit_status(p);
        if (rc != 0) {
            char *tail = tool_stderr_tail(st.err_out);

            msg = g_strdup_printf("%s exited with %d%s%s", argv[0], rc,
                                  tail ? ": " : "", tail ? tail : "");
            g_free(tail);
        }
        if (out) {
            *out = st.out;
            st.out = NULL;
        }
    } else {
        msg = g_strdup_printf("%s was killed by a signal", argv[0]);
    }
    while (g_main_context_iteration(ctx, FALSE))
        ;
    g_main_context_pop_thread_default(ctx);
    g_main_context_unref(ctx);
    g_object_unref(c);
    if (st.out)
        g_bytes_unref(st.out);
    if (st.err_out)
        g_bytes_unref(st.err_out);
    g_object_unref(p);
    if (why && msg)
        *why = msg;
    else
        g_free(msg);
    return rc;
}

/* rm -r for the scratch folders made here */
static void rm_tree(const char *path)
{
    GDir *d = g_dir_open(path, 0, NULL);
    const char *n;

    if (d) {
        while ((n = g_dir_read_name(d)) != NULL) {
            char *c = g_build_filename(path, n, NULL);

            if (g_file_test(c, G_FILE_TEST_IS_DIR) &&
                !g_file_test(c, G_FILE_TEST_IS_SYMLINK))
                rm_tree(c);
            else
                g_unlink(c);
            g_free(c);
        }
        g_dir_close(d);
    }
    g_rmdir(path);
}

/* ================================================================== */
/*  LaTeX formulas: typeset by pdflatex, rasterised by poppler        */
/* ================================================================== */

#define TEX_TIMEOUT_S  30u
#define TEX_MAX_SRC    4000          /* longer formulas stay as source  */
#define TEX_PAD_PT     1.0           /* air around an inline box (TeX pt) */
#define TEX_DISPLAY_W  "15cm"        /* line width for display environments */

/* One formula. The caller fills `tex` and `crop`; tex_render() fills the
 * rest. The picture is coverage only (alpha), coloured when it is shown. */
typedef struct {
    char    *tex;        /* LaTeX for one box, made by tex_wrap() */
    gboolean crop;       /* display: trim to the ink; inline: keep TeX's box */
    gboolean ok;
    int      w, h;       /* pixels */
    double   baseline;   /* pixels from the bottom edge up to the baseline */
    guchar  *alpha;      /* w*h coverage, g_free */
} TexBox;

/* Unicode that models put inside $…$, which pdflatex would reject in
 * math. Entries starting with \ ^ or _ are wrapped in \ensuremath so they
 * also work inside \text{}. */
static const struct { gunichar u; const char *tex; } TEX_UNI[] = {
    { 0x03B1, "\\alpha" },   { 0x03B2, "\\beta" },    { 0x03B3, "\\gamma" },
    { 0x03B4, "\\delta" },   { 0x03B5, "\\varepsilon" }, { 0x03B6, "\\zeta" },
    { 0x03B7, "\\eta" },     { 0x03B8, "\\theta" },   { 0x03B9, "\\iota" },
    { 0x03BA, "\\kappa" },   { 0x03BB, "\\lambda" },  { 0x03BC, "\\mu" },
    { 0x00B5, "\\mu" },      { 0x03BD, "\\nu" },      { 0x03BE, "\\xi" },
    { 0x03BF, "o" },         { 0x03C0, "\\pi" },      { 0x03C1, "\\rho" },
    { 0x03C2, "\\varsigma" },{ 0x03C3, "\\sigma" },   { 0x03C4, "\\tau" },
    { 0x03C5, "\\upsilon" }, { 0x03C6, "\\varphi" },  { 0x03C7, "\\chi" },
    { 0x03C8, "\\psi" },     { 0x03C9, "\\omega" },   { 0x03F5, "\\epsilon" },
    { 0x03D1, "\\vartheta" },{ 0x03D5, "\\phi" },     { 0x03F1, "\\varrho" },
    { 0x03D6, "\\varpi" },   { 0x0393, "\\Gamma" },   { 0x0394, "\\Delta" },
    { 0x0398, "\\Theta" },   { 0x039B, "\\Lambda" },  { 0x039E, "\\Xi" },
    { 0x03A0, "\\Pi" },      { 0x03A3, "\\Sigma" },   { 0x03A5, "\\Upsilon" },
    { 0x03A6, "\\Phi" },     { 0x03A8, "\\Psi" },     { 0x03A9, "\\Omega" },
    { 0x2126, "\\Omega" },   { 0x0391, "A" },         { 0x0392, "B" },
    { 0x0395, "E" },         { 0x0396, "Z" },         { 0x0397, "H" },
    { 0x0399, "I" },         { 0x039A, "K" },         { 0x039C, "M" },
    { 0x039D, "N" },         { 0x039F, "O" },         { 0x03A1, "P" },
    { 0x03A4, "T" },         { 0x03A7, "X" },
    { 0x00B1, "\\pm" },      { 0x2213, "\\mp" },      { 0x00D7, "\\times" },
    { 0x00F7, "\\div" },     { 0x00B7, "\\cdot" },    { 0x22C5, "\\cdot" },
    { 0x2219, "\\cdot" },    { 0x2218, "\\circ" },    { 0x2212, "-" },
    { 0x2264, "\\leq" },     { 0x2265, "\\geq" },     { 0x2A7D, "\\leqslant" },
    { 0x2A7E, "\\geqslant" },{ 0x2260, "\\neq" },     { 0x2248, "\\approx" },
    { 0x2261, "\\equiv" },   { 0x223C, "\\sim" },     { 0x2243, "\\simeq" },
    { 0x2245, "\\cong" },    { 0x221D, "\\propto" },  { 0x221E, "\\infty" },
    { 0x2202, "\\partial" }, { 0x2207, "\\nabla" },   { 0x2211, "\\sum" },
    { 0x220F, "\\prod" },    { 0x222B, "\\int" },     { 0x222C, "\\iint" },
    { 0x222E, "\\oint" },    { 0x221A, "\\surd" },    { 0x2208, "\\in" },
    { 0x2209, "\\notin" },   { 0x220B, "\\ni" },      { 0x2282, "\\subset" },
    { 0x2283, "\\supset" },  { 0x2286, "\\subseteq" },{ 0x2287, "\\supseteq" },
    { 0x222A, "\\cup" },     { 0x2229, "\\cap" },     { 0x2205, "\\emptyset" },
    { 0x2200, "\\forall" },  { 0x2203, "\\exists" },  { 0x00AC, "\\neg" },
    { 0x2227, "\\wedge" },   { 0x2228, "\\vee" },     { 0x2192, "\\to" },
    { 0x2190, "\\leftarrow" },{ 0x2194, "\\leftrightarrow" },
    { 0x21D2, "\\Rightarrow" },{ 0x21D0, "\\Leftarrow" },
    { 0x21D4, "\\Leftrightarrow" },{ 0x21A6, "\\mapsto" },
    { 0x27F6, "\\longrightarrow" },{ 0x27F9, "\\Longrightarrow" },
    { 0x2191, "\\uparrow" }, { 0x2193, "\\downarrow" },
    { 0x27E8, "\\langle" },  { 0x27E9, "\\rangle" },  { 0x2016, "\\|" },
    { 0x2225, "\\parallel" },{ 0x22A5, "\\perp" },    { 0x2223, "\\mid" },
    { 0x00B0, "^{\\circ}" }, { 0x2032, "'" },         { 0x2033, "''" },
    { 0x2026, "\\ldots" },   { 0x22EF, "\\cdots" },   { 0x22EE, "\\vdots" },
    { 0x22F1, "\\ddots" },   { 0x211D, "\\mathbb{R}" },{ 0x2115, "\\mathbb{N}" },
    { 0x2124, "\\mathbb{Z}" },{ 0x211A, "\\mathbb{Q}" },{ 0x2102, "\\mathbb{C}" },
    { 0x2113, "\\ell" },     { 0x210F, "\\hbar" },    { 0x2297, "\\otimes" },
    { 0x2295, "\\oplus" },   { 0x226A, "\\ll" },      { 0x226B, "\\gg" },
    { 0x2272, "\\lesssim" }, { 0x2273, "\\gtrsim" },  { 0x230A, "\\lfloor" },
    { 0x230B, "\\rfloor" },  { 0x2308, "\\lceil" },   { 0x2309, "\\rceil" },
    { 0x2020, "\\dagger" },  { 0x2021, "\\ddagger" }, { 0x2217, "*" },
    { 0x22A4, "\\top" },     { 0x2216, "\\setminus" },{ 0x211C, "\\Re" },
    { 0x2111, "\\Im" },      { 0x2135, "\\aleph" },   { 0x2220, "\\angle" },
    { 0x2254, ":=" },        { 0x2070, "^{0}" },      { 0x00B9, "^{1}" },
    { 0x00B2, "^{2}" },      { 0x00B3, "^{3}" },      { 0x2074, "^{4}" },
    { 0x2075, "^{5}" },      { 0x2076, "^{6}" },      { 0x2077, "^{7}" },
    { 0x2078, "^{8}" },      { 0x2079, "^{9}" },      { 0x207A, "^{+}" },
    { 0x207B, "^{-}" },      { 0x207F, "^{n}" },      { 0x2080, "_{0}" },
    { 0x2081, "_{1}" },      { 0x2082, "_{2}" },      { 0x2083, "_{3}" },
    { 0x2084, "_{4}" },      { 0x2085, "_{5}" },      { 0x2086, "_{6}" },
    { 0x2087, "_{7}" },      { 0x2088, "_{8}" },      { 0x2089, "_{9}" },
    { 0x1D62, "_{i}" },      { 0x2C7C, "_{j}" },      { 0x00A0, "~" },
    { 0x2009, "\\," },       { 0x202F, "\\," },       { 0x200B, "" },
    { 0xFEFF, "" },
};

/* Control words a formula may not use: file access, definitions,
 * catcodes, the output routine. Everything starting with \pdf too. */
static const char *const TEX_DENY[] = {
    "input", "include", "includeonly", "InputIfFileExists", "IfFileExists",
    "write", "immediate", "openout", "openin", "closeout", "closein", "read",
    "readline", "catcode", "lccode", "uccode", "mathcode", "sfcode",
    "delcode", "def", "edef", "gdef", "xdef", "let", "futurelet", "global",
    "outer", "csname", "scantokens", "newcommand", "renewcommand",
    "providecommand", "DeclareRobustCommand", "newenvironment",
    "renewenvironment", "DeclareMathOperator", "usepackage",
    "RequirePackage", "documentclass", "makeatletter", "special",
    "shipout", "output", "everypar", "everymath", "everydisplay",
    "everyhbox", "everyvbox", "everyjob", "everyeof", "everycr", "message",
    "typeout", "errmessage", "errhelp", "loop", "jobname", "endinput",
    "dump", "setbox", "batchmode", "nonstopmode", "scrollmode",
    "errorstopmode", "directlua", "latelua", NULL
};

static gboolean tex_safe(const char *s)
{
    gsize n = strlen(s);
    int depth = 0;
    const char *p;

    if (n == 0 || n > TEX_MAX_SRC || strstr(s, "^^") || strstr(s, "{document}"))
        return FALSE;
    for (p = s; *p; p++) {
        if (*p == '\\') {
            const char *q = p + 1;

            if (g_ascii_isalpha(*q)) {
                const char *const *d;

                while (g_ascii_isalpha(*q))
                    q++;
                if (q - p > 3 && !strncmp(p + 1, "pdf", 3))
                    return FALSE;
                for (d = TEX_DENY; *d; d++)
                    if (strlen(*d) == (gsize)(q - p - 1) &&
                        !strncmp(p + 1, *d, (gsize)(q - p - 1)))
                        return FALSE;
                p = q - 1;
            } else if (*q) {
                p++;                         /* \{ \} \\ \$ \% … */
            }
            continue;
        }
        if (*p == '{')
            depth++;
        else if (*p == '}' && --depth < 0)
            return FALSE;
    }
    return depth == 0;
}

/* Unicode -> TeX; and a bare % or # (a comment / a macro parameter to
 * TeX, almost always meant literally in a chat) is escaped */
static void tex_append_source(GString *o, const char *src)
{
    const char *p = src;
    gboolean bs = FALSE;               /* after an odd run of backslashes */

    while (*p) {
        gunichar u;
        const char *rep = NULL;
        guint k;

        if ((guchar)*p < 0x80) {
            if ((*p == '%' || *p == '#') && !bs)
                g_string_append_c(o, '\\');
            bs = (*p == '\\') ? !bs : FALSE;
            g_string_append_c(o, *p++);
            continue;
        }
        bs = FALSE;
        u = g_utf8_get_char_validated(p, -1);
        if (u == (gunichar)-1 || u == (gunichar)-2) {
            p++;                               /* stray byte: dropped */
            continue;
        }
        for (k = 0; k < G_N_ELEMENTS(TEX_UNI); k++)
            if (TEX_UNI[k].u == u) {
                rep = TEX_UNI[k].tex;
                break;
            }
        if (!rep)
            g_string_append_len(o, p, g_utf8_next_char(p) - p);
        else if (*rep == '\\' || *rep == '^' || *rep == '_')
            g_string_append_printf(o, "\\ensuremath{%s}", rep);
        else
            g_string_append(o, rep);
        p = g_utf8_next_char(p);
    }
}

static const char *const TEX_DISPLAY_ENVS[] = {
    "equation", "align", "gather", "multline", "flalign", "alignat",
    "eqnarray", "displaymath", NULL
};

/* "\begin{align*}…" -> TRUE when it opens a display environment */
static gboolean tex_is_display_env(const char *s)
{
    const char *e;
    const char *const *d;
    gsize n;

    while (g_ascii_isspace(*s))
        s++;
    if (!g_str_has_prefix(s, "\\begin{"))
        return FALSE;
    s += 7;
    if (!(e = strchr(s, '}')))
        return FALSE;
    n = (gsize)(e - s);
    if (n && s[n - 1] == '*')
        n--;
    for (d = TEX_DISPLAY_ENVS; *d; d++)
        if (strlen(*d) == n && !strncmp(s, *d, n))
            return TRUE;
    return FALSE;
}

/* equation -> equation* and so on: one formula per picture, so the
 * numbers would all read (1) */
static void tex_unnumber(GString *s)
{
    const char *const *d;

    for (d = TEX_DISPLAY_ENVS; *d; d++) {
        char *pat[2], *rep[2];
        int k;

        if (!strcmp(*d, "displaymath"))
            continue;
        pat[0] = g_strdup_printf("\\begin{%s}", *d);
        pat[1] = g_strdup_printf("\\end{%s}", *d);
        rep[0] = g_strdup_printf("\\begin{%s*}", *d);
        rep[1] = g_strdup_printf("\\end{%s*}", *d);
        for (k = 0; k < 2; k++)
            g_string_replace(s, pat[k], rep[k], 0);
        for (k = 0; k < 2; k++) {
            g_free(pat[k]);
            g_free(rep[k]);
        }
    }
}

/* the formula as one LaTeX box, or NULL when it may not be compiled */
static char *tex_wrap(const char *src, gboolean display)
{
    GString *b = g_string_new(NULL);
    char *out;

    tex_append_source(b, src);
    g_strstrip(b->str);
    b->len = strlen(b->str);
    if (!b->len || !tex_safe(b->str)) {
        g_string_free(b, TRUE);
        return NULL;
    }
    if (display && tex_is_display_env(b->str)) {
        tex_unnumber(b);
        out = g_strdup_printf("\\begin{minipage}{" TEX_DISPLAY_W "}%s"
                              "\\end{minipage}", b->str);
    } else if (display && (strstr(b->str, "\\tag") ||
                           strstr(b->str, "\\label") ||
                           (strstr(b->str, "\\\\") &&
                            !strstr(b->str, "\\begin{")))) {
        /* \tag, \label and bare line breaks need an environment */
        out = g_strdup_printf("\\begin{minipage}{" TEX_DISPLAY_W "}"
                              "\\begin{gather*}%s\\end{gather*}"
                              "\\end{minipage}", b->str);
    } else {
        out = g_strdup_printf(display ? "$\\displaystyle %s$" : "$%s$", b->str);
    }
    g_string_free(b, TRUE);
    return out;
}

/* Each formula is set in \eqbox, its size is written to eq.dep and it is
 * shipped as a page of exactly that size (plus a 1pt margin), so page k
 * of the PDF belongs to line k of eq.dep. The KaTeX/MathJax shorthands
 * models assume (\R, \abs, \argmax, …) are provided. */
static const char TEX_PREAMBLE[] =
    "\\documentclass[10pt]{article}\n"
    "\\usepackage{amsmath,amssymb}\n"
    "\\IfFileExists{mathtools.sty}{\\usepackage{mathtools}}{}\n"
    "\\IfFileExists{bm.sty}{\\usepackage{bm}}{}\n"
    "\\IfFileExists{mathrsfs.sty}{\\usepackage{mathrsfs}}{}\n"
    "\\IfFileExists{cancel.sty}{\\usepackage{cancel}}{}\n"
    "\\usepackage{color}\n"
    "\\providecommand\\R{\\mathbb{R}}\\providecommand\\N{\\mathbb{N}}\n"
    "\\providecommand\\Z{\\mathbb{Z}}\\providecommand\\Q{\\mathbb{Q}}\n"
    "\\providecommand\\C{\\mathbb{C}}\\providecommand\\E{\\mathbb{E}}\n"
    "\\providecommand\\abs[1]{\\left\\lvert #1\\right\\rvert}\n"
    "\\providecommand\\norm[1]{\\left\\lVert #1\\right\\rVert}\n"
    "\\providecommand\\dd{\\mathrm{d}}\n"
    "\\providecommand\\argmax{\\operatorname*{arg\\,max}}\n"
    "\\providecommand\\argmin{\\operatorname*{arg\\,min}}\n"
    "\\providecommand\\tr{\\operatorname{tr}}\\providecommand\\Tr{\\operatorname{Tr}}\n"
    "\\providecommand\\diag{\\operatorname{diag}}\\providecommand\\sgn{\\operatorname{sgn}}\n"
    "\\providecommand\\erf{\\operatorname{erf}}\\providecommand\\Var{\\operatorname{Var}}\n"
    "\\providecommand\\Cov{\\operatorname{Cov}}\\providecommand\\rank{\\operatorname{rank}}\n"
    "\\providecommand\\bra[1]{\\langle #1\\rvert}\\providecommand\\ket[1]{\\lvert #1\\rangle}\n"
    "\\pagestyle{empty}\n"
    "\\hoffset=-1in \\voffset=-1in\n"
    "\\newsavebox\\eqbox\n"
    "\\newdimen\\eqpad \\eqpad=1pt\n"
    "\\newwrite\\eqdep\n"
    "\\immediate\\openout\\eqdep=\\jobname.dep\n"
    "\\newcommand\\eqship[1]{%\n"
    "  \\pdfpagewidth=\\dimexpr\\wd\\eqbox+2\\eqpad\\relax\n"
    "  \\pdfpageheight=\\dimexpr\\ht\\eqbox+\\dp\\eqbox+2\\eqpad\\relax\n"
    "  \\immediate\\write\\eqdep{#1 \\the\\wd\\eqbox\\space"
    "\\the\\ht\\eqbox\\space\\the\\dp\\eqbox}%\n"
    "  \\shipout\\vbox{\\kern\\eqpad\\hbox{\\kern\\eqpad\\box\\eqbox"
    "\\kern\\eqpad}\\kern\\eqpad}}\n"
    "\\begin{document}\n";

/* page -> coverage; `s` is pixels per PDF point */
static gboolean tex_raster(PopplerPage *pg, double s, TexBox *b, double ht_pt)
{
    double pw = 0.0, ph = 0.0;
    cairo_surface_t *surf;
    cairo_t *cr;
    const guchar *px;
    int W, H, stride, x, y, x0, y0, x1, y1;

    poppler_page_get_size(pg, &pw, &ph);
    W = iceil(pw * s);
    H = iceil(ph * s);
    if (W < 1 || H < 1 || W > 6000 || H > 6000)
        return FALSE;
    surf = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, W, H);
    if (cairo_surface_status(surf) != CAIRO_STATUS_SUCCESS) {
        cairo_surface_destroy(surf);
        return FALSE;
    }
    cr = cairo_create(surf);
    cairo_scale(cr, s, s);
    poppler_page_render(pg, cr);         /* no paper: the background stays clear */
    cairo_destroy(cr);
    cairo_surface_flush(surf);
    px = cairo_image_surface_get_data(surf);
    stride = cairo_image_surface_get_stride(surf);

    x0 = W;
    y0 = H;
    x1 = y1 = -1;
    for (y = 0; y < H; y++) {
        const guint32 *row = (const guint32 *)(px + (gsize)y * (gsize)stride);

        for (x = 0; x < W; x++)
            if (row[x] >> 24) {
                if (x < x0) x0 = x;
                if (x > x1) x1 = x;
                if (y < y0) y0 = y;
                if (y > y1) y1 = y;
            }
    }
    if (x1 < 0) {                        /* nothing was inked */
        cairo_surface_destroy(surf);
        return FALSE;
    }
    if (b->crop) {
        int m = iceil(2.0 * s);

        x0 = MAX(0, x0 - m);
        y0 = MAX(0, y0 - m);
        x1 = MIN(W - 1, x1 + m);
        y1 = MIN(H - 1, y1 + m);
    } else {
        x0 = y0 = 0;
        x1 = W - 1;
        y1 = H - 1;
    }
    b->w = x1 - x0 + 1;
    b->h = y1 - y0 + 1;
    b->alpha = g_malloc((gsize)b->w * (gsize)b->h);
    for (y = 0; y < b->h; y++) {
        const guint32 *row =
            (const guint32 *)(px + (gsize)(y + y0) * (gsize)stride);

        for (x = 0; x < b->w; x++)
            b->alpha[(gsize)y * (gsize)b->w + (gsize)x] =
                (guchar)(row[x + x0] >> 24);
    }
    /* the baseline lies pad + height below the top edge; TeX pt -> bp */
    b->baseline = b->crop ? 0.0
                          : (double)H - (TEX_PAD_PT + ht_pt) * (72.0 / 72.27) * s;
    b->ok = TRUE;
    cairo_surface_destroy(surf);
    return TRUE;
}

/* Typesets every box in one pdflatex run (a second and third run pick up
 * whatever a fatal error further up kept from being shipped). A formula
 * with an error is left with ok == FALSE. Returns FALSE with *why when
 * TeX itself is not usable: not installed, timed out, no output. `s` is
 * output pixels per PDF point. */
static gboolean tex_render(TexBox **boxes, guint n, double s,
                           GCancellable *cancel, char **why)
{
    static const char *const argv[] = {
        "pdflatex", "-interaction=nonstopmode", "-no-shell-escape",
        "eq.tex", NULL
    };
    GError *err = NULL;
    char *dir = g_dir_make_tmp("ollama-gui-tex-XXXXXX", &err);
    char *tex_path, *log_path, *dep_path, *pdf_path;
    gboolean *done, ran = FALSE;
    guint pass, i;

    if (!dir) {
        *why = g_strdup(err->message);
        g_error_free(err);
        return FALSE;
    }
    tex_path = g_build_filename(dir, "eq.tex", NULL);
    log_path = g_build_filename(dir, "eq.log", NULL);
    dep_path = g_build_filename(dir, "eq.dep", NULL);
    pdf_path = g_build_filename(dir, "eq.pdf", NULL);
    done = g_new0(gboolean, n);

    for (pass = 0; pass < 3; pass++) {
        GString *src = g_string_new(TEX_PREAMBLE);
        char *log = NULL, *dep = NULL, *w = NULL, *first_err = NULL;
        guint todo = 0, finished = 0;
        int rc;

        for (i = 0; i < n; i++) {
            if (done[i])
                continue;
            if (!boxes[i]->tex) {          /* refused by tex_wrap() */
                done[i] = TRUE;
                continue;
            }
            g_string_append_printf(src, "\\typeout{@@EQ %u}\n"
                                        "\\sbox\\eqbox{%s}\\eqship{%u}\n",
                                   i, boxes[i]->tex, i);
            todo++;
        }
        g_string_append(src, "\\typeout{@@EQ END}\n\\end{document}\n");
        if (!todo) {
            g_string_free(src, TRUE);
            ran = TRUE;
            break;
        }
        g_unlink(pdf_path);
        g_unlink(dep_path);
        g_unlink(log_path);
        if (!g_file_set_contents(tex_path, src->str, (gssize)src->len, &err)) {
            *why = g_strdup(err->message);
            g_clear_error(&err);
            g_string_free(src, TRUE);
            break;
        }
        g_string_free(src, TRUE);
        rc = run_tool(argv, dir, TEX_TIMEOUT_S, cancel, NULL, &w);
        if (rc < 0) {                      /* missing, timed out, cancelled */
            *why = w;
            break;
        }
        g_free(w);

        /* errors, by the formula they belong to */
        if (g_file_get_contents(log_path, &log, NULL, NULL)) {
            char **lines = g_strsplit(log, "\n", -1);
            guint cur = G_MAXUINT, k;

            for (k = 0; lines[k]; k++) {
                if (g_str_has_prefix(lines[k], "@@EQ ")) {
                    cur = g_ascii_isdigit(lines[k][5])
                          ? (guint)strtoul(lines[k] + 5, NULL, 10) : G_MAXUINT;
                } else if (lines[k][0] == '!' && lines[k][1] == ' ') {
                    if (cur < n && !done[cur]) {
                        done[cur] = TRUE;
                        finished++;
                    }
                    if (!first_err)
                        first_err = g_strdup(g_strchomp(lines[k] + 2));
                }
            }
            g_strfreev(lines);
        }
        /* the shipped pages, in order */
        if (g_file_get_contents(dep_path, &dep, NULL, NULL)) {
            char *uri = g_filename_to_uri(pdf_path, NULL, NULL);
            PopplerDocument *doc =
                uri ? poppler_document_new_from_file(uri, NULL, NULL) : NULL;
            int pages = doc ? poppler_document_get_n_pages(doc) : 0;
            char **lines = g_strsplit(dep, "\n", -1);
            int k = 0, l;

            for (l = 0; lines[l]; l++) {
                char **f = g_strsplit(lines[l], " ", -1);

                if (g_strv_length(f) >= 4 && g_ascii_isdigit(f[0][0])) {
                    guint idx = (guint)strtoul(f[0], NULL, 10);

                    if (idx < n && !done[idx]) {
                        if (k < pages) {
                            PopplerPage *pg = poppler_document_get_page(doc, k);

                            if (pg) {
                                tex_raster(pg, s, boxes[idx],
                                           g_ascii_strtod(f[2], NULL));
                                g_object_unref(pg);
                            }
                        }
                        done[idx] = TRUE;
                        finished++;
                    }
                    k++;
                }
                g_strfreev(f);
            }
            g_strfreev(lines);
            if (doc)
                g_object_unref(doc);
            g_free(uri);
        }
        g_free(log);
        g_free(dep);
        if (finished) {
            ran = TRUE;
        } else {                           /* this run produced nothing */
            if (!ran)
                *why = g_strdup_printf("pdflatex produced no formulas%s%s",
                                       first_err ? ": " : "",
                                       first_err ? first_err : "");
            g_free(first_err);
            break;
        }
        g_free(first_err);
    }
    rm_tree(dir);
    g_free(done);
    g_free(tex_path);
    g_free(log_path);
    g_free(dep_path);
    g_free(pdf_path);
    g_free(dir);
    return ran;
}

/* ---- finding formulas in Markdown --------------------------------- */

typedef struct {
    gsize    start, end;       /* bytes of the span, delimiters included */
    gsize    bstart, bend;     /* bytes of the formula inside them */
    gboolean display;
} MathSpan;

typedef struct {
    gboolean in_fence;         /* inside a ``` or ~~~ block */
    char     fence_ch;
    gsize    fence_len;
} FenceState;

/* the next unescaped `close` at or after `from`; (gsize)-1 when a blank
 * line (*blank) or the end of the text comes first */
static gsize math_close(const char *t, gsize from, gsize n, const char *close,
                        gboolean *blank)
{
    gsize cl = strlen(close), i;

    *blank = FALSE;
    for (i = from; i + cl <= n; i++) {
        if (t[i] == '\n') {
            gsize j = i + 1;

            while (j < n && (t[j] == ' ' || t[j] == '\t' || t[j] == '\r'))
                j++;
            if (j < n && t[j] == '\n') {
                *blank = TRUE;
                return (gsize)-1;
            }
        }
        if (!strncmp(t + i, close, cl))
            return i;
        if (t[i] == '\\')
            i++;                           /* skip what it escapes */
    }
    return (gsize)-1;
}

/* pandoc's rule for $…$: no space inside either dollar, the closing one
 * not followed by a digit, all on one line. The first bare $ decides: it
 * closes the formula or there is none ("$5 and $10" stays text). */
static gsize math_inline_close(const char *t, gsize from, gsize n)
{
    gsize i;

    for (i = from; i < n && t[i] != '\n'; i++) {
        if (t[i] == '\\') {
            i++;
            continue;
        }
        if (t[i] != '$')
            continue;
        if (t[i - 1] != ' ' && t[i - 1] != '\t' &&
            !(i + 1 < n && (g_ascii_isdigit(t[i + 1]) || t[i + 1] == '$')))
            return i;
        return (gsize)-1;
    }
    return (gsize)-1;
}

static void math_add(GArray *out, const char *t, gsize s, gsize e, gsize bs,
                     gsize be, gboolean display)
{
    MathSpan sp;
    gsize k;

    for (k = bs; k < be && g_ascii_isspace(t[k]); k++)
        ;
    if (k == be)                           /* $$  $$: nothing to typeset */
        return;
    sp.start = s;
    sp.end = e;
    sp.bstart = bs;
    sp.bend = be;
    sp.display = display;
    g_array_append_val(out, sp);
}

enum { FENCE_NONE = 0, FENCE_CODE, FENCE_OPEN, FENCE_CLOSE };

/* The line starting at i, as far as code fences go: ordinary text, a
 * line of code, or a fence that opens or closes a block (fs is updated).
 * *le gets the line end; *info (may be NULL) where an opening fence's
 * info string ("python") starts. Shared by the math and Markdown passes
 * so that both see the same code. */
static int fence_line(const char *t, gsize i, gsize n, FenceState *fs,
                      gsize *le, gsize *info)
{
    gsize j = i, r = 0, e = i;

    while (e < n && t[e] != '\n')
        e++;
    *le = e;
    while (j < e && j < i + 3 && t[j] == ' ')
        j++;
    if (j < e && (t[j] == '`' || t[j] == '~'))
        while (j + r < e && t[j + r] == t[j])
            r++;
    if (fs->in_fence) {
        if (r >= fs->fence_len && t[j] == fs->fence_ch) {
            gsize k = j + r;

            while (k < e && g_ascii_isspace(t[k]))
                k++;
            if (k == e) {
                fs->in_fence = FALSE;
                return FENCE_CLOSE;
            }
        }
        return FENCE_CODE;
    }
    if (r >= 3 && !(t[j] == '`' && memchr(t + j + r, '`', e - j - r))) {
        fs->in_fence = TRUE;
        fs->fence_ch = t[j];
        fs->fence_len = r;
        if (info)
            *info = j + r;
        return FENCE_OPEN;
    }
    return FENCE_NONE;
}

/* Formulas in a piece of Markdown that starts at a line start when `bol`.
 * Fenced blocks and `code spans` are skipped; `fs` carries the fence state
 * from one call to the next. With `final` FALSE (text still streaming), a
 * display opener whose closer has not arrived stops the scan, and
 * *consumed says where: the caller looks again from there. */
static GArray *math_find(const char *t, gboolean bol, gboolean final,
                         FenceState *fs, gsize *consumed)
{
    GArray *out = g_array_new(FALSE, FALSE, sizeof(MathSpan));
    gsize n = strlen(t), i = 0;

    *consumed = n;
    while (i < n) {
        gboolean blank;
        gsize e;
        char c;

        if (bol) {                         /* code fences */
            gsize le;

            if (fence_line(t, i, n, fs, &le, NULL) != FENCE_NONE) {
                i = (le < n) ? le + 1 : n;
                continue;
            }
            bol = FALSE;
        }
        c = t[i];
        if (c == '\n') {
            bol = TRUE;
            i++;
        } else if (c == '`') {             /* a code span: up to the same run */
            gsize r = 0, j;

            while (i + r < n && t[i + r] == '`')
                r++;
            for (j = i + r; j < n; ) {
                if (t[j] == '`') {
                    gsize k = 0;

                    while (j + k < n && t[j + k] == '`')
                        k++;
                    if (k == r)
                        break;
                    j += k;
                } else {
                    j++;
                }
            }
            i = (j < n) ? j + r : i + r;
        } else if (c == '$' && i + 1 < n && t[i + 1] == '$') {
            e = math_close(t, i + 2, n, "$$", &blank);
            if (e != (gsize)-1) {
                math_add(out, t, i, e + 2, i + 2, e, TRUE);
                i = e + 2;
            } else if (!final && !blank) {
                *consumed = i;
                break;
            } else {
                i += 2;
            }
        } else if (c == '$') {
            e = (i + 1 < n && !g_ascii_isspace(t[i + 1]))
                ? math_inline_close(t, i + 1, n) : (gsize)-1;
            if (e != (gsize)-1) {
                math_add(out, t, i, e + 1, i + 1, e, FALSE);
                i = e + 1;
            } else {
                i++;
            }
        } else if (c == '\\' && i + 1 < n && (t[i + 1] == '(' || t[i + 1] == '[')) {
            gboolean disp = t[i + 1] == '[';

            e = math_close(t, i + 2, n, disp ? "\\]" : "\\)", &blank);
            if (e != (gsize)-1) {
                math_add(out, t, i, e + 2, i + 2, e, disp);
                i = e + 2;
            } else if (!final && !blank) {
                *consumed = i;
                break;
            } else {
                i += 2;
            }
        } else if (c == '\\' && g_str_has_prefix(t + i, "\\begin{") &&
                   tex_is_display_env(t + i)) {
            const char *nb = t + i + 7, *ne = strchr(nb, '}');
            char *close = g_strdup_printf("\\end{%.*s}", (int)(ne - nb), nb);

            e = math_close(t, (gsize)(ne - t) + 1, n, close, &blank);
            if (e != (gsize)-1) {
                gsize end = e + strlen(close);

                math_add(out, t, i, end, i, end, TRUE);
                i = end;
            } else if (!final && !blank) {
                *consumed = i;
                g_free(close);
                break;
            } else {
                i += 7;
            }
            g_free(close);
        } else if (c == '\\' && i + 1 < n) {
            i += 2;                        /* \$ \\ \` … */
        } else {
            i++;
        }
    }
    return out;
}

/* ---- Markdown: the part of it chat models write -------------------- */

/* What the transcript does with a stretch of a reply. Markup is hidden,
 * not deleted, so that copying a selection gives the Markdown back as it
 * was written; decorations (bullets, rules, tables) are inserted and
 * left out of copies. */
typedef enum {
    MD_HIDE,          /* [start, end): markup, not shown */
    MD_TAG,           /* [start, end): style `tag`; "link" has its URL in arg */
    MD_DECO,          /* insert arg at start, style `tag`, paragraph `para` */
    MD_TABLE          /* [start, end): a table's lines, shown as text in columns */
} MdKind;

typedef struct {
    MdKind      kind;
    gsize       start, end;
    const char *tag;            /* a static style name */
    const char *para;           /* MD_DECO: the paragraph style, or NULL */
    char       *arg;            /* link URL, decoration text */
    GPtrArray  *rows;           /* MD_TABLE: rows (GPtrArray of char*), header first */
    char       *align;          /* MD_TABLE: 'l', 'c' or 'r' per column */
} MdOp;

static const char *const MD_HEADINGS[] = {
    "md-h1", "md-h2", "md-h3", "md-h4", "md-h5", "md-h6"
};
#define MD_LIST_LEVELS 5
static const char *const MD_LISTS[MD_LIST_LEVELS] = {
    "md-li0", "md-li1", "md-li2", "md-li3", "md-li4"
};

static void md_op_free(gpointer p)
{
    MdOp *o = p;

    g_free(o->arg);
    if (o->rows)
        g_ptr_array_unref(o->rows);
    g_free(o->align);
    g_free(o);
}

static MdOp *md_op(GPtrArray *ops, MdKind k, gsize s, gsize e,
                   const char *tag, char *arg)
{
    MdOp *o = g_new0(MdOp, 1);

    o->kind = k;
    o->start = s;
    o->end = e;
    o->tag = tag;
    o->arg = arg;
    g_ptr_array_add(ops, o);
    return o;
}

static gsize md_line_end(const char *t, gsize i, gsize n)
{
    while (i < n && t[i] != '\n')
        i++;
    return i;
}

/* the formula starting at i / the one covering i (spans are in order) */
static const MathSpan *md_math_at(GArray *math, gsize i)
{
    guint k;

    for (k = 0; math && k < math->len; k++) {
        const MathSpan *m = &g_array_index(math, MathSpan, k);

        if (m->start == i)
            return m;
        if (m->start > i)
            break;
    }
    return NULL;
}

static const MathSpan *md_math_over(GArray *math, gsize i)
{
    guint k;

    for (k = 0; math && k < math->len; k++) {
        const MathSpan *m = &g_array_index(math, MathSpan, k);

        if (m->start < i && m->end > i)
            return m;
        if (m->start >= i)
            break;
    }
    return NULL;
}

static gboolean md_starts(const char *t, gsize i, gsize e, const char *p)
{
    gsize l = strlen(p);

    return e - i >= l && !strncmp(t + i, p, l);
}

/* the closing backtick run of the code span opening at i, or 0 */
static gsize md_code_end(const char *t, gsize i, gsize e, gsize *run)
{
    gsize r = 0, j;

    while (i + r < e && t[i + r] == '`')
        r++;
    *run = r;
    for (j = i + r; j < e; ) {
        if (t[j] == '`') {
            gsize k = 0;

            while (j + k < e && t[j + k] == '`')
                k++;
            if (k == r)
                return j;
            j += k;
        } else {
            j++;
        }
    }
    return 0;
}

/* where an atom (code span, formula) starting at j ends, else j */
static gsize md_skip_atom(const char *t, gsize j, gsize e, GArray *math)
{
    if (t[j] == '`') {
        gsize r, c = md_code_end(t, j, e, &r);

        return c ? c + r : j + r;
    }
    if (t[j] == '$' || t[j] == '\\') {
        const MathSpan *m = md_math_at(math, j);

        if (m)
            return m->end;
    }
    return j;
}

/* the closing run for emphasis that opened with r times c before `from`:
 * the same length, not after a space, and for _ not inside a word */
static gsize md_closer(const char *t, gsize from, gsize e, char c, gsize r,
                       GArray *math)
{
    gsize j = from;

    while (j < e) {
        gsize k = md_skip_atom(t, j, e, math);

        if (k != j) {
            j = k;
        } else if (t[j] == '\\' && j + 1 < e) {
            j += 2;
        } else if (t[j] == c) {
            gsize run = 0;

            while (j + run < e && t[j + run] == c)
                run++;
            if (run == r && j > from && !g_ascii_isspace(t[j - 1]) &&
                !(c == '_' && j + r < e && g_ascii_isalnum(t[j + r])))
                return j;
            j += run;
        } else {
            j++;
        }
    }
    return 0;
}

/* [text](url) or ![alt](url) at i: the URL, with the text in [*ts, *te)
 * and the whole in [i, *end); NULL when it is not one */
static char *md_link(const char *t, gsize i, gsize e, GArray *math,
                     gsize *ts, gsize *te, gsize *end)
{
    gsize j = i, p, u;
    int depth = 1, par = 0;
    char *url, *sp;

    if (t[j] == '!')
        j++;
    if (j >= e || t[j] != '[')
        return NULL;
    *ts = j + 1;
    for (j = j + 1; j < e; j++) {
        gsize k = md_skip_atom(t, j, e, math);

        if (k != j) {
            j = k - 1;
        } else if (t[j] == '\\') {
            j++;
        } else if (t[j] == '[') {
            depth++;
        } else if (t[j] == ']' && --depth == 0) {
            break;
        }
    }
    if (j + 1 >= e || t[j + 1] != '(')
        return NULL;
    *te = j;
    u = j + 2;
    for (p = u; p < e; p++) {
        if (t[p] == '(')
            par++;
        else if (t[p] == ')' && par-- == 0)
            break;
    }
    if (p >= e)
        return NULL;
    *end = p + 1;
    url = g_strstrip(g_strndup(t + u, p - u));
    if ((sp = strpbrk(url, " \t")))        /* [a](url "title") */
        *sp = '\0';
    if (*url == '<' && url[strlen(url) - 1] == '>') {
        url[strlen(url) - 1] = '\0';
        memmove(url, url + 1, strlen(url));
    }
    if (!*url) {
        g_free(url);
        return NULL;
    }
    return url;
}

/* a bare http(s) URL at i: its end, trailing punctuation left out */
static gsize md_bare_url(const char *t, gsize i, gsize e)
{
    gsize j = i;
    int par = 0;

    while (j < e && !g_ascii_isspace(t[j]) && !strchr("<>\"`", t[j])) {
        if (t[j] == '(')
            par++;
        else if (t[j] == ')' && --par < 0)
            break;
        j++;
    }
    while (j > i && strchr(".,;:!?'*_", t[j - 1]))
        j--;
    return j;
}

/* a web address starting at i (http://, https:// or www.; s is where the
 * text began): its end, with the address to open in *url (www. gets
 * https://); i when there is none */
static gsize md_url_start(const char *t, gsize s, gsize i, gsize e, char **url)
{
    char p = i > s ? t[i - 1] : ' ';
    gsize k, sch;

    *url = NULL;
    if (g_ascii_isalnum(p) || strchr("/.@-_", p))   /* inside a word or path */
        return i;
    if (md_starts(t, i, e, "http://") || md_starts(t, i, e, "https://")) {
        sch = t[i + 4] == 's' ? 8 : 7;
        k = md_bare_url(t, i, e);
        if (k <= i + sch)
            return i;
        *url = g_strndup(t + i, k - i);
        return k;
    }
    if (md_starts(t, i, e, "www.") && i + 4 < e && g_ascii_isalnum(t[i + 4])) {
        k = md_bare_url(t, i, e);
        if (k <= i + 4 || !memchr(t + i + 4, '.', k - i - 4))
            return i;                      /* "www.x" without a domain */
        *url = g_strdup_printf("https://%.*s", (int)(k - i), t + i);
        return k;
    }
    return i;
}

/* inline Markdown in [s, e): emphasis, code, links, escapes */
static void md_inline(const char *t, gsize s, gsize e, GArray *math,
                      GPtrArray *ops)
{
    gsize i = s;

    while (i < e) {
        char c = t[i];
        gsize k, ts, te, end, r;
        char *url;

        if (c == '`') {                    /* code span */
            gsize cl = md_code_end(t, i, e, &r);

            if (cl) {
                md_op(ops, MD_HIDE, i, i + r, NULL, NULL);
                md_op(ops, MD_TAG, i + r, cl, "md-code", NULL);
                md_op(ops, MD_HIDE, cl, cl + r, NULL, NULL);
                i = cl + r;
            } else {
                i += r;
            }
        } else if ((c == '$' || c == '\\') && (k = md_skip_atom(t, i, e, math)) != i) {
            i = k;                         /* a formula */
        } else if (c == '\\' && i + 1 < e && g_ascii_ispunct(t[i + 1])) {
            md_op(ops, MD_HIDE, i, i + 1, NULL, NULL);
            i += 2;                        /* \* \_ \# … */
        } else if ((c == '[' || (c == '!' && i + 1 < e && t[i + 1] == '[')) &&
                   (url = md_link(t, i, e, math, &ts, &te, &end))) {
            guint mark, q;

            md_op(ops, MD_HIDE, i, ts, NULL, NULL);
            md_op(ops, MD_TAG, ts, te, "link", url);
            mark = ops->len;
            md_inline(t, ts, te, math, ops);
            for (q = ops->len; q-- > mark; ) {   /* a URL as the label: one link */
                const MdOp *in = g_ptr_array_index(ops, q);

                if (in->kind == MD_TAG && !strcmp(in->tag, "link"))
                    g_ptr_array_remove_index(ops, q);
            }
            md_op(ops, MD_HIDE, te, end, NULL, NULL);
            i = end;
        } else if (c == '<' && (md_starts(t, i + 1, e, "http://") ||
                                md_starts(t, i + 1, e, "https://"))) {
            for (k = i + 1; k < e && t[k] != '>' && !g_ascii_isspace(t[k]); k++)
                ;
            if (k < e && t[k] == '>') {
                md_op(ops, MD_HIDE, i, i + 1, NULL, NULL);
                md_op(ops, MD_TAG, i + 1, k, "link", g_strndup(t + i + 1, k - i - 1));
                md_op(ops, MD_HIDE, k, k + 1, NULL, NULL);
                i = k + 1;
            } else {
                i++;
            }
        } else if ((c == 'h' || c == 'w') &&
                   (k = md_url_start(t, s, i, e, &url)) > i) {
            md_op(ops, MD_TAG, i, k, "link", url);
            i = k;
        } else if (c == '*' || c == '_' || c == '~') {
            gsize cl = 0;

            for (r = 0; i + r < e && t[i + r] == c; r++)
                ;
            if ((c == '~' ? r == 2 : r <= 3) && i + r < e &&
                !g_ascii_isspace(t[i + r]) &&
                !(c == '_' && i > 0 && g_ascii_isalnum(t[i - 1])))
                cl = md_closer(t, i + r, e, c, r, math);
            if (cl) {
                md_op(ops, MD_HIDE, i, i + r, NULL, NULL);
                md_op(ops, MD_HIDE, cl, cl + r, NULL, NULL);
                if (c == '~')
                    md_op(ops, MD_TAG, i + r, cl, "md-s", NULL);
                if (c != '~' && r >= 2)
                    md_op(ops, MD_TAG, i + r, cl, "md-b", NULL);
                if (c != '~' && (r & 1))
                    md_op(ops, MD_TAG, i + r, cl, "md-i", NULL);
                md_inline(t, i + r, cl, math, ops);
                i = cl + r;
            } else {
                i += r;
            }
        } else {
            i++;
        }
    }
}

/* |---|:--:| */
static gboolean md_delim_row(const char *t, gsize s, gsize e)
{
    gboolean dash = FALSE, pipe = FALSE;

    for (; s < e; s++) {
        if (t[s] == '-')
            dash = TRUE;
        else if (t[s] == '|')
            pipe = TRUE;
        else if (!strchr(": \t\r", t[s]))
            return FALSE;
    }
    return dash && pipe;
}

/* "| a | b |" -> "a", "b" (an escaped \| stays in its cell) */
static GPtrArray *md_cells(const char *t, gsize s, gsize e)
{
    GPtrArray *c = g_ptr_array_new_with_free_func(g_free);
    gsize a, j;

    while (s < e && g_ascii_isspace(t[s]))
        s++;
    while (e > s && g_ascii_isspace(t[e - 1]))
        e--;
    if (s < e && t[s] == '|')
        s++;
    if (e > s && t[e - 1] == '|' && !(e - 1 > s && t[e - 2] == '\\'))
        e--;
    for (a = j = s; j <= e; j++)
        if (j == e || (t[j] == '|' && !(j > s && t[j - 1] == '\\'))) {
            g_ptr_array_add(c, g_strstrip(g_strndup(t + a, j - a)));
            a = j + 1;
        }
    return c;
}

/* three or more of one of - * _ and nothing else */
static gboolean md_rule(const char *t, gsize s, gsize e)
{
    char c = t[s];
    int k = 0;

    if (c != '-' && c != '*' && c != '_')
        return FALSE;
    for (; s < e; s++) {
        if (t[s] == c)
            k++;
        else if (!strchr(" \t\r", t[s]))
            return FALSE;
    }
    return k >= 3;
}

/* Markdown in a piece of a reply. `t` starts at a line start when `bol`;
 * [0, *consumed) is what math_find took, and `math` its formulas, which
 * are atoms here. Fills `ops` (when `emit`) and carries the fence state
 * `fs` along. *consumed moves back to the start of a table whose rows
 * are still arriving; formulas from there on, or inside a table, are
 * dropped from `math`. */
static void md_find(const char *t, gboolean bol, gboolean final, FenceState *fs,
                    GArray *math, gsize *consumed, GPtrArray *ops, gboolean emit)
{
    GArray *tables = g_array_new(FALSE, FALSE, sizeof(gsize));
    gsize n = strlen(t), lim = *consumed, i = 0;
    guint k;

    while (i < lim) {
        gsize le, nl, info = 0, cs, lvl, a;
        const MathSpan *m;
        MdOp *o;
        int f;

        if (!bol) {                        /* the rest of a line begun before */
            le = md_line_end(t, i, n);
            if (emit)
                md_inline(t, i, MIN(le, lim), math, ops);
            i = (le < lim) ? le + 1 : lim;
            bol = TRUE;
            continue;
        }
        f = fence_line(t, i, n, fs, &le, &info);
        nl = (le < n) ? le + 1 : le;       /* the line and its newline */
        if (!emit) {
            i = nl;
            continue;
        }
        if (f == FENCE_CODE) {
            md_op(ops, MD_TAG, i, nl, "md-pre", NULL);
            i = nl;
            continue;
        }
        if (f == FENCE_CLOSE) {
            md_op(ops, MD_HIDE, i, nl, NULL, NULL);
            i = nl;
            continue;
        }
        if (f == FENCE_OPEN) {             /* ```python: "python" as a label */
            gsize w;

            while (info < le && g_ascii_isspace(t[info]))
                info++;
            for (w = info; w < le && !g_ascii_isspace(t[w]); w++)
                ;
            if (w > info) {
                md_op(ops, MD_HIDE, i, info, NULL, NULL);
                if (w < le)
                    md_op(ops, MD_HIDE, w, le, NULL, NULL);
                md_op(ops, MD_TAG, i, nl, "md-lang", NULL);
            } else {
                md_op(ops, MD_HIDE, i, nl, NULL, NULL);
            }
            i = nl;
            continue;
        }
        if ((m = md_math_over(math, i))) { /* inside a display formula */
            if (m->end < le)
                md_inline(t, m->end, MIN(le, lim), math, ops);
            i = nl;
            continue;
        }
        for (cs = i; cs < le && t[cs] == ' '; cs++)
            ;
        if (cs == le || t[cs] == '\r') {   /* blank */
            i = nl;
            continue;
        }

        /* table: a row starting with |, a delimiter row below it */
        if (t[cs] == '|') {
            if (nl >= lim && !final) {     /* the delimiter row may follow */
                *consumed = i;
                break;
            }
            if (nl < lim) {
                gsize l2e = md_line_end(t, nl, n), te;

                if (md_delim_row(t, nl, l2e)) {
                    GPtrArray *rows = g_ptr_array_new_with_free_func(
                                          (GDestroyNotify)g_ptr_array_unref);
                    GPtrArray *al = md_cells(t, nl, l2e);
                    char *align = g_malloc0(al->len + 1);
                    guint c;

                    te = (l2e < n) ? l2e + 1 : l2e;
                    while (te < lim) {     /* rows: lines with a | */
                        gsize re = md_line_end(t, te, n), q = te;

                        while (q < re && t[q] == ' ')
                            q++;
                        if (q == re || t[q] == '\r' || !memchr(t + te, '|', re - te))
                            break;
                        te = (re < n) ? re + 1 : re;
                    }
                    if (te >= lim && !final) {   /* more rows may come */
                        g_ptr_array_unref(rows);
                        g_ptr_array_unref(al);
                        g_free(align);
                        *consumed = i;
                        break;
                    }
                    for (c = 0; c < al->len; c++) {
                        const char *d = g_ptr_array_index(al, c);
                        gsize dl = strlen(d);
                        gboolean lc = dl && d[0] == ':', rc = dl && d[dl - 1] == ':';

                        align[c] = (lc && rc) ? 'c' : rc ? 'r' : 'l';
                    }
                    g_ptr_array_add(rows, md_cells(t, i, le));
                    for (a = l2e < n ? l2e + 1 : l2e; a < te; ) {
                        gsize re = md_line_end(t, a, n);

                        g_ptr_array_add(rows, md_cells(t, a, re));
                        a = (re < n) ? re + 1 : re;
                    }
                    o = md_op(ops, MD_TABLE, i, te, NULL, NULL);
                    o->rows = rows;
                    o->align = align;
                    md_op(ops, MD_HIDE, i, te, NULL, NULL);
                    g_array_append_val(tables, i);
                    g_array_append_val(tables, te);
                    g_ptr_array_unref(al);
                    i = te;
                    continue;
                }
            }
        }
        if (md_rule(t, cs, le)) {          /* --- *** ___ */
            md_op(ops, MD_HIDE, i, le, NULL, NULL);
            o = md_op(ops, MD_DECO, i, i, "md-rule",
                      g_strdup("──────────────────────────────"));
            o->para = "md-hr";
            md_op(ops, MD_TAG, i, nl, "md-hr", NULL);
            i = nl;
            continue;
        }
        if (t[cs] == '#' && cs - i <= 3) { /* # heading */
            gsize h = 0;

            while (cs + h < le && t[cs + h] == '#')
                h++;
            if (h <= 6 && (cs + h == le || t[cs + h] == ' ' || t[cs + h] == '\t')) {
                gsize b, c2;

                for (a = cs + h; a < le && (t[a] == ' ' || t[a] == '\t'); a++)
                    ;
                for (b = le; b > a && g_ascii_isspace(t[b - 1]); b--)
                    ;
                for (c2 = b; c2 > a && t[c2 - 1] == '#'; c2--)
                    ;                      /* closing ### */
                if (c2 < b && (c2 == a || t[c2 - 1] == ' '))
                    for (b = c2; b > a && t[b - 1] == ' '; b--)
                        ;
                md_op(ops, MD_HIDE, i, a, NULL, NULL);
                if (b < le)
                    md_op(ops, MD_HIDE, b, le, NULL, NULL);
                md_op(ops, MD_TAG, i, nl, MD_HEADINGS[h - 1], NULL);
                md_inline(t, a, b, math, ops);
                i = nl;
                continue;
            }
        }
        if (t[cs] == '>' && cs - i <= 3) { /* > quote (>> as one) */
            for (a = cs; a < le && (t[a] == '>' || t[a] == ' '); a++)
                ;
            md_op(ops, MD_HIDE, i, a, NULL, NULL);
            o = md_op(ops, MD_DECO, i, i, "md-quote-bar", g_strdup("▎ "));
            o->para = "md-quote";
            md_op(ops, MD_TAG, i, nl, "md-quote", NULL);
            md_inline(t, a, le, math, ops);
            i = nl;
            continue;
        }
        lvl = MIN((cs - i) / 2, MD_LIST_LEVELS - 1);
        if ((t[cs] == '-' || t[cs] == '*' || t[cs] == '+') && cs + 1 < le &&
            (t[cs + 1] == ' ' || t[cs + 1] == '\t')) {       /* - item */
            const char *mark = lvl == 0 ? "•  " : lvl == 1 ? "◦  " : "▪  ";

            for (a = cs + 1; a < le && (t[a] == ' ' || t[a] == '\t'); a++)
                ;
            if (a + 2 < le && t[a] == '[' && strchr(" xX", t[a + 1]) &&
                t[a + 2] == ']' && (a + 3 == le || t[a + 3] == ' ')) {
                mark = t[a + 1] == ' ' ? "☐  " : "☑  ";      /* - [ ] task */
                for (a += 3; a < le && t[a] == ' '; a++)
                    ;
            }
            md_op(ops, MD_HIDE, i, a, NULL, NULL);
            o = md_op(ops, MD_DECO, i, i, "md-bullet", g_strdup(mark));
            o->para = MD_LISTS[lvl];
            md_op(ops, MD_TAG, i, nl, MD_LISTS[lvl], NULL);
            md_inline(t, a, le, math, ops);
            i = nl;
            continue;
        }
        for (a = cs; a < le && a - cs < 9 && g_ascii_isdigit(t[a]); a++)
            ;
        if (a > cs && a < le && (t[a] == '.' || t[a] == ')') &&
            (a + 1 == le || t[a + 1] == ' ')) {               /* 1. item */
            if (cs > i)
                md_op(ops, MD_HIDE, i, cs, NULL, NULL);
            md_op(ops, MD_TAG, i, nl, MD_LISTS[lvl], NULL);
            md_inline(t, a + 1, le, math, ops);
            i = nl;
            continue;
        }
        md_inline(t, i, le, math, ops);    /* a paragraph line */
        i = nl;
    }

    /* formulas past the new end, or inside a table, are not placed */
    for (k = math ? math->len : 0; k-- > 0; ) {
        const MathSpan *m = &g_array_index(math, MathSpan, k);
        gboolean drop = m->start >= *consumed;
        guint q;

        for (q = 0; !drop && q + 1 < tables->len; q += 2)
            drop = m->start >= g_array_index(tables, gsize, q) &&
                   m->start < g_array_index(tables, gsize, q + 1);
        if (drop)
            g_array_remove_index(math, k);
    }
    g_array_unref(tables);
}

/* tag order for Pango markup: outer (earlier start, later end) first */
static gint md_tag_order(gconstpointer a, gconstpointer b)
{
    const MdOp *x = *(const MdOp *const *)a, *y = *(const MdOp *const *)b;

    if (x->start != y->start)
        return x->start < y->start ? -1 : 1;
    if (x->end != y->end)
        return x->end > y->end ? -1 : 1;
    return 0;
}

/* Pango markup, used to measure table cells: a link is drawn underlined
 * (<a href> is GtkLabel's, Pango refuses it and the cell lost its styles) */
static void md_markup_tag(GString *o, const MdOp *op, gboolean open)
{
    const char *n = !strcmp(op->tag, "md-b") ? "b" : !strcmp(op->tag, "md-i") ? "i"
                  : !strcmp(op->tag, "md-s") ? "s" : !strcmp(op->tag, "md-code") ? "tt"
                  : !strcmp(op->tag, "link") ? "u" : NULL;

    if (n)
        g_string_append_printf(o, open ? "<%s>" : "</%s>", n);
}

/* a table cell's Markdown as Pango markup (bold, italic, code, links) */
static char *md_cell_markup(const char *cell)
{
    GPtrArray *ops = g_ptr_array_new_with_free_func(md_op_free);
    GPtrArray *tags = g_ptr_array_new(), *stack = g_ptr_array_new();
    gsize n = strlen(cell), i;
    guchar *hide = g_new0(guchar, n + 1);
    GString *o = g_string_new(NULL);
    guint k = 0, q;

    md_inline(cell, 0, n, NULL, ops);
    for (q = 0; q < ops->len; q++) {
        MdOp *op = g_ptr_array_index(ops, q);

        if (op->kind == MD_HIDE)
            memset(hide + op->start, 1, op->end - op->start);
        else if (op->kind == MD_TAG && op->end > op->start)
            g_ptr_array_add(tags, op);
    }
    g_ptr_array_sort(tags, md_tag_order);
    for (i = 0; ; ) {
        while (stack->len &&
               ((MdOp *)g_ptr_array_index(stack, stack->len - 1))->end <= i) {
            md_markup_tag(o, g_ptr_array_index(stack, stack->len - 1), FALSE);
            g_ptr_array_remove_index(stack, stack->len - 1);
        }
        if (i >= n)
            break;
        while (k < tags->len && ((MdOp *)g_ptr_array_index(tags, k))->start == i) {
            md_markup_tag(o, g_ptr_array_index(tags, k), TRUE);
            g_ptr_array_add(stack, g_ptr_array_index(tags, k));
            k++;
        }
        {
            gsize cl = (gsize)(g_utf8_next_char(cell + i) - (cell + i));

            if (i + cl > n)
                cl = n - i;
            if (!hide[i]) {
                char *esc = g_markup_escape_text(cell + i, (gssize)cl);

                g_string_append(o, esc);
                g_free(esc);
            }
            i += cl;
        }
    }
    g_ptr_array_unref(stack);
    g_ptr_array_unref(tags);
    g_ptr_array_unref(ops);
    g_free(hide);
    return g_string_free(o, FALSE);
}

/* ================================================================== */
/*  documents: text out of PDF, OOXML, ODF, EPUB and older formats    */
/* ================================================================== */

#define DOC_TEXT_MAX       ((gsize)32u * 1024u * 1024u)  /* text kept per file */
#define DOC_ZIP_ENTRY_MAX  ((gsize)256u * 1024u * 1024u)
#define PDF_SCAN_PAGES     8      /* scanned pages sent as images without OCR */
#define PDF_SCAN_DPI       150.0
#define CONVERT_TIMEOUT_S  60u
#define SOFFICE_TIMEOUT_S  180u

/* the formats this section reads (or hands to a converter) */
static const char DOC_EXTS[] =
    " pdf doc dot docx docm dotx dotm odt ott ods ots odp otp odg fodt fods"
    " fodp rtf xls xlt xlsx xlsm ppt pps pot pptx pptm ppsx epub wpd wps wri"
    " pages numbers key sxw sxc sxi abw hwp ";

typedef enum { DOC_NONE = 0, DOC_PDF, DOC_ZIP, DOC_OTHER } DocType;

/* "Paper.PDF" -> "pdf": letters and digits only, "" when there is none */
static char *file_ext(const char *name)
{
    const char *dot = name ? strrchr(name, '.') : NULL;
    char *e;
    gsize i;

    if (!dot || !dot[1] || strlen(dot + 1) > 8)
        return g_strdup("");
    e = g_ascii_strdown(dot + 1, -1);
    for (i = 0; e[i]; i++)
        if (!g_ascii_isalnum(e[i])) {
            e[0] = '\0';
            break;
        }
    return e;
}

static gboolean ext_in(const char *ext, const char *list)
{
    char *k;
    gboolean r;

    if (!ext || !*ext)
        return FALSE;
    k = g_strdup_printf(" %s ", ext);
    r = strstr(list, k) != NULL;
    g_free(k);
    return r;
}

static DocType doc_sniff(const char *d, gsize n, const char *ext)
{
    if (n >= 5 && !memcmp(d, "%PDF-", 5))
        return DOC_PDF;
    if (n >= 4 && !memcmp(d, "PK\003\004", 4))
        return DOC_ZIP;
    if (n >= 8 && !memcmp(d, "\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", 8))
        return DOC_OTHER;                  /* OLE2: .doc .xls .ppt */
    if (n >= 5 && !memcmp(d, "{\\rtf", 5))
        return DOC_OTHER;
    return ext_in(ext, DOC_EXTS) ? DOC_OTHER : DOC_NONE;
}

/* valid UTF-8, no NULs, LF line ends, form feeds as blank lines */
static char *bytes_to_text(const char *d, gsize n)
{
    GString *s = g_string_sized_new(n + 1);
    char *out;
    gsize i;

    for (i = 0; i < n; i++) {
        if (d[i] == '\0')
            continue;
        if (d[i] == '\r') {
            if (i + 1 < n && d[i + 1] == '\n')
                continue;
            g_string_append_c(s, '\n');
        } else if (d[i] == '\f') {
            g_string_append(s, "\n\n");
        } else {
            g_string_append_c(s, d[i]);
        }
    }
    out = g_utf8_make_valid(s->str, (gssize)s->len);
    g_string_free(s, TRUE);
    return out;
}

/* no trailing blanks on a line, at most one empty line in a row, no
 * blank lines at either end */
static char *tidy_text(const char *in)
{
    GString *o = g_string_sized_new(strlen(in) + 1);
    const char *p = in;
    int nl = 0;

    while (*p == '\n')
        p++;
    for (; *p; p++) {
        if (*p == '\n') {
            while (o->len && (o->str[o->len - 1] == ' ' ||
                              o->str[o->len - 1] == '\t'))
                g_string_truncate(o, o->len - 1);
            if (++nl <= 2)
                g_string_append_c(o, '\n');
            continue;
        }
        nl = 0;
        g_string_append_c(o, *p);
    }
    while (o->len && g_ascii_isspace(o->str[o->len - 1]))
        g_string_truncate(o, o->len - 1);
    return g_string_free(o, FALSE);
}

/* ---- PDF (poppler) ------------------------------------------------- */

static cairo_status_t png_sink(void *closure, const unsigned char *data,
                               unsigned int len)
{
    g_byte_array_append(closure, data, len);
    return CAIRO_STATUS_SUCCESS;
}

/* How far the attachment reader has got with a document, in pages
 * (g_atomic_int access: the main loop shows it in the status line). */
typedef struct {
    gint done, total;
} DocProgress;

/* one page as a PNG on white, at most max_px on its longer side */
static GBytes *pdf_page_png(PopplerPage *pg, double dpi, double max_px)
{
    double pw = 0.0, ph = 0.0, s = dpi / 72.0;
    cairo_surface_t *surf;
    cairo_t *cr;
    GByteArray *ba;
    int W, H;

    poppler_page_get_size(pg, &pw, &ph);
    if (pw <= 0.0 || ph <= 0.0)
        return NULL;
    if (MAX(pw, ph) * s > max_px)
        s = max_px / MAX(pw, ph);
    W = iceil(pw * s);
    H = iceil(ph * s);
    surf = cairo_image_surface_create(CAIRO_FORMAT_RGB24, W, H);
    cr = cairo_create(surf);
    cairo_set_source_rgb(cr, 1.0, 1.0, 1.0);
    cairo_paint(cr);
    cairo_scale(cr, s, s);
    poppler_page_render(pg, cr);
    cairo_destroy(cr);
    ba = g_byte_array_new();
    if (cairo_surface_write_to_png_stream(surf, png_sink, ba) != CAIRO_STATUS_SUCCESS) {
        g_byte_array_unref(ba);
        cairo_surface_destroy(surf);
        return NULL;
    }
    cairo_surface_destroy(surf);
    return g_byte_array_free_to_bytes(ba);
}

/* tesseract's languages: $OLLAMA_GUI_OCR_LANG if set, else English and
 * Norwegian when both are installed, else what is there */
static char *ocr_langs(GCancellable *cancel)
{
    static const char *const argv[] = { "tesseract", "--list-langs", NULL };
    const char *env = g_getenv("OLLAMA_GUI_OCR_LANG");
    gboolean eng = FALSE, nor = FALSE;
    char *other = NULL, *pick, *txt, **lines;
    GBytes *out = NULL;
    gsize n = 0;
    const char *d;
    guint i;

    if (env && *env)
        return g_strdup(env);
    if (run_tool(argv, NULL, 20, cancel, &out, NULL) != 0 || !out) {
        if (out)
            g_bytes_unref(out);
        return g_strdup("eng");
    }
    d = g_bytes_get_data(out, &n);
    txt = bytes_to_text(d, n);
    lines = g_strsplit(txt, "\n", -1);
    for (i = 0; lines[i]; i++) {
        char *l = g_strstrip(lines[i]);

        if (!*l || strchr(l, ' ') || !strcmp(l, "osd"))
            continue;                      /* the header line, the script model */
        if (!strcmp(l, "eng"))
            eng = TRUE;
        else if (!strcmp(l, "nor"))
            nor = TRUE;
        else if (!other)
            other = g_strdup(l);
    }
    pick = g_strdup(eng && nor ? "eng+nor" : eng ? "eng" : nor ? "nor"
                    : other ? other : "eng");
    g_free(other);
    g_strfreev(lines);
    g_free(txt);
    g_bytes_unref(out);
    return pick;
}

/* one scanned page through tesseract at 300 dpi; NULL when it reads
 * nothing (a blank page) or fails */
static char *ocr_page(PopplerPage *pg, const char *dir, const char *langs,
                      GCancellable *cancel)
{
    const char *argv[] = { "tesseract", "page.png", "stdout", "-l", langs, NULL };
    GBytes *png = pdf_page_png(pg, 300.0, 4200.0), *out = NULL;
    char *path, *txt = NULL;
    gsize n = 0;
    const char *d;

    if (!png)
        return NULL;
    path = g_build_filename(dir, "page.png", NULL);
    d = g_bytes_get_data(png, &n);
    if (g_file_set_contents(path, d, (gssize)n, NULL) &&
        run_tool(argv, dir, 180, cancel, &out, NULL) == 0 && out) {
        gsize on = 0;
        const char *od = g_bytes_get_data(out, &on);
        char *raw = bytes_to_text(od, on);

        txt = tidy_text(raw);
        g_free(raw);
        if (!*txt) {
            g_free(txt);
            txt = NULL;
        }
    }
    if (out)
        g_bytes_unref(out);
    g_unlink(path);
    g_free(path);
    g_bytes_unref(png);
    return txt;
}

#define PDF_PAGE_INK  16     /* fewer printed characters: a scanned page */

static gsize ink_count(const char *t)
{
    gsize n = 0;

    for (; t && *t; t++)
        if (!g_ascii_isspace(*t))
            n++;
    return n;
}

/* Every page, marked [page N]. Pages with a text layer give their text.
 * When `pngs` is given (an attachment, not a converted file), a page
 * without one is read by tesseract if it is installed; if it is not, the
 * page goes into `pngs` as an image (up to PDF_SCAN_PAGES of them), and
 * the text says which page each image is and which were left out. */
static char *pdf_text(GBytes *b, GPtrArray *pngs, GCancellable *cancel,
                      DocProgress *prog, char **kind, char **why)
{
    GError *err = NULL;
    PopplerDocument *doc = poppler_document_new_from_bytes(b, NULL, &err);
    char *raw, *out, *langs = NULL, *ocr_dir = NULL;
    gboolean ocr_checked = FALSE;
    GString *s, *k;
    gsize ink = 0;
    int n, i, ocred = 0, imaged = 0, missed = 0;

    if (!doc) {
        *why = g_strdup_printf("PDF: %s", err ? err->message : "cannot be read");
        g_clear_error(&err);
        return NULL;
    }
    n = poppler_document_get_n_pages(doc);
    if (prog) {
        g_atomic_int_set(&prog->done, 0);
        g_atomic_int_set(&prog->total, n);
    }
    s = g_string_new(NULL);
    for (i = 0; i < n; i++) {
        PopplerPage *pg;
        char *t;
        gsize pink;

        if (cancel && g_cancellable_is_cancelled(cancel))
            break;
        pg = poppler_document_get_page(doc, i);
        t = pg ? poppler_page_get_text(pg) : NULL;
        pink = ink_count(t);
        if (pg && pngs && pink < PDF_PAGE_INK) {      /* no text layer here */
            char *o = NULL;

            if (!ocr_checked) {            /* first scanned page: OCR at hand? */
                char *tess = g_find_program_in_path("tesseract");

                ocr_checked = TRUE;
                if (tess) {
                    langs = ocr_langs(cancel);
                    ocr_dir = g_dir_make_tmp("ollama-gui-ocr-XXXXXX", NULL);
                }
                g_free(tess);
            }
            if (ocr_dir) {
                o = ocr_page(pg, ocr_dir, langs, cancel);
                ocred++;
                g_free(t);
                t = o ? o : g_strdup("(no text on this page)");
                pink = ink_count(o);
            } else if (pngs->len < PDF_SCAN_PAGES) {
                GBytes *png = pdf_page_png(pg, PDF_SCAN_DPI, 2400.0);

                if (png) {
                    g_ptr_array_add(pngs, png);
                    imaged++;
                    g_free(t);
                    t = g_strdup_printf("(scanned: sent as image %u)", pngs->len);
                    pink = 0;
                }
            } else {
                missed++;
                g_free(t);
                t = g_strdup("(scanned page: not sent)");
                pink = 0;
            }
        }
        ink += pink;
        g_string_append_printf(s, "%s[page %d]\n%s", i ? "\n\n" : "", i + 1,
                               t ? t : "");
        g_free(t);
        if (pg)
            g_object_unref(pg);
        if (prog)
            g_atomic_int_set(&prog->done, i + 1);
        if (s->len > DOC_TEXT_MAX) {
            g_string_append_printf(s, "\n\n[… text cut after page %d of %d]",
                                   i + 1, n);
            break;
        }
    }
    if (ocr_dir) {
        rm_tree(ocr_dir);
        g_free(ocr_dir);
    }
    g_free(langs);
    g_object_unref(doc);

    k = g_string_new(NULL);
    g_string_printf(k, "PDF, %d page%s", n, n == 1 ? "" : "s");
    if (ocred)
        g_string_append_printf(k, ", %d read by OCR", ocred);
    if (imaged)
        g_string_append_printf(k, ", %d as images", imaged);
    if (missed)
        g_string_append_printf(k, ", %d scanned pages left out (install "
                                  "tesseract-ocr to read them all)", missed);
    *kind = g_string_free(k, FALSE);
    if (!ink && !(pngs && pngs->len)) {
        g_string_free(s, TRUE);
        *why = g_strdup(ocred ? "OCR found no text in the PDF"
                              : "the PDF has no text layer");
        return NULL;
    }                    /* page images alone: the text says which is which */
    raw = bytes_to_text(s->str, s->len);
    out = tidy_text(raw);
    g_free(raw);
    g_string_free(s, TRUE);
    return out;
}

/* ---- ZIP containers (DOCX, PPTX, XLSX, ODF, EPUB) ------------------ */

typedef struct {
    char   *name;
    guint   method;
    guint32 csize, usize, lho;
} ZipEnt;

static void zip_ent_free(gpointer p)
{
    ZipEnt *e = p;

    g_free(e->name);
    g_free(e);
}

static guint rd16(const guchar *p)
{
    return (guint)p[0] | (guint)p[1] << 8;
}

static guint32 rd32(const guchar *p)
{
    return (guint32)p[0] | (guint32)p[1] << 8 | (guint32)p[2] << 16 |
           (guint32)p[3] << 24;
}

/* the central directory, or NULL when this is no ZIP */
static GPtrArray *zip_list(const guchar *d, gsize n)
{
    gsize i, eocd = 0, p, cd_off, cd_end;
    gboolean found = FALSE;
    GPtrArray *out;
    guint k, count;

    if (n < 22)
        return NULL;
    for (i = n - 22; ; i--) {
        if (rd32(d + i) == 0x06054b50u) {
            eocd = i;
            found = TRUE;
            break;
        }
        if (i == 0 || n - i > 22 + 0xffff)
            break;
    }
    if (!found)
        return NULL;
    count = rd16(d + eocd + 10);
    cd_off = rd32(d + eocd + 16);
    cd_end = cd_off + rd32(d + eocd + 12);
    if (cd_off > n || cd_end > n || cd_end < cd_off)
        return NULL;
    out = g_ptr_array_new_with_free_func(zip_ent_free);
    for (p = cd_off, k = 0; k < count; k++) {
        guint nl, el, cl;
        ZipEnt *e;

        if (p + 46 > cd_end || rd32(d + p) != 0x02014b50u)
            break;
        nl = rd16(d + p + 28);
        el = rd16(d + p + 30);
        cl = rd16(d + p + 32);
        if (p + 46 + nl > cd_end)
            break;
        e = g_new0(ZipEnt, 1);
        e->method = rd16(d + p + 10);
        e->csize = rd32(d + p + 20);
        e->usize = rd32(d + p + 24);
        e->lho = rd32(d + p + 42);
        e->name = g_strndup((const char *)d + p + 46, nl);
        g_ptr_array_add(out, e);
        p += 46 + nl + el + cl;
    }
    return out;
}

static const ZipEnt *zip_find(GPtrArray *z, const char *name)
{
    guint i;

    for (i = 0; i < z->len; i++)
        if (!strcmp(((ZipEnt *)g_ptr_array_index(z, i))->name, name))
            return g_ptr_array_index(z, i);
    return NULL;
}

/* one member, inflated and NUL-terminated; NULL when it cannot be read */
static char *zip_read(const guchar *d, gsize n, const ZipEnt *e, gsize *len)
{
    gsize off;
    char *out;

    if (!e || (gsize)e->lho + 30 > n || rd32(d + e->lho) != 0x04034b50u)
        return NULL;
    off = (gsize)e->lho + 30 + rd16(d + e->lho + 26) + rd16(d + e->lho + 28);
    if (off > n || e->csize > n - off || e->usize > DOC_ZIP_ENTRY_MAX)
        return NULL;
    out = g_malloc((gsize)e->usize + 1);
    if (e->method == 0) {                  /* stored */
        if (e->csize != e->usize) {
            g_free(out);
            return NULL;
        }
        memcpy(out, d + off, e->usize);
    } else if (e->method == 8) {           /* deflated */
        GZlibDecompressor *z = g_zlib_decompressor_new(G_ZLIB_COMPRESSOR_FORMAT_RAW);
        gsize ip = 0, op = 0;
        gboolean ok = FALSE;

        for (;;) {
            gsize r = 0, w = 0;
            GError *err = NULL;
            GConverterResult cr = g_converter_convert(G_CONVERTER(z),
                d + off + ip, e->csize - ip, out + op,
                (gsize)e->usize + 1 - op, G_CONVERTER_INPUT_AT_END,
                &r, &w, &err);

            if (cr == G_CONVERTER_ERROR) {
                g_clear_error(&err);
                break;
            }
            ip += r;
            op += w;
            if (cr == G_CONVERTER_FINISHED) {
                ok = (op == e->usize);
                break;
            }
            if (!r && !w)
                break;
        }
        g_object_unref(z);
        if (!ok) {
            g_free(out);
            return NULL;
        }
    } else {
        g_free(out);
        return NULL;
    }
    out[e->usize] = '\0';
    if (len)
        *len = e->usize;
    return out;
}

/* members named prefix<N>suffix, in the order of N */
typedef struct { int num; const ZipEnt *e; } ZipNum;

static gint zipnum_cmp(gconstpointer a, gconstpointer b)
{
    return ((const ZipNum *)a)->num - ((const ZipNum *)b)->num;
}

static GArray *zip_numbered(GPtrArray *z, const char *prefix, const char *suffix)
{
    GArray *a = g_array_new(FALSE, FALSE, sizeof(ZipNum));
    gsize pl = strlen(prefix), sl = strlen(suffix);
    guint i;

    for (i = 0; i < z->len; i++) {
        const ZipEnt *e = g_ptr_array_index(z, i);
        gsize nl = strlen(e->name), k;
        ZipNum zn;

        if (nl <= pl + sl || strncmp(e->name, prefix, pl) ||
            strcmp(e->name + nl - sl, suffix))
            continue;
        for (k = pl; k < nl - sl && g_ascii_isdigit(e->name[k]); k++)
            ;
        if (k != nl - sl)
            continue;
        zn.num = atoi(e->name + pl);
        zn.e = e;
        g_array_append_val(a, zn);
    }
    g_array_sort(a, zipnum_cmp);
    return a;
}

/* ---- XML -> text (GMarkup) ---------------------------------------- */

static const char *lname(const char *q)        /* "w:t" -> "t" */
{
    const char *c = strrchr(q, ':');

    return c ? c + 1 : q;
}

static void xml_parse(const char *xml, gsize len, const GMarkupParser *ps,
                      gpointer ud)
{
    GMarkupParseContext *c;

    if (len >= 3 && !memcmp(xml, "\xef\xbb\xbf", 3)) {   /* BOM */
        xml += 3;
        len -= 3;
    }
    c = g_markup_parse_context_new(ps, 0, ud, NULL);
    /* a parse error (or the size cap) keeps the text read so far */
    if (g_markup_parse_context_parse(c, xml, (gssize)len, NULL))
        g_markup_parse_context_end_parse(c, NULL);
    g_markup_parse_context_free(c);
}

/* OOXML (Word, PowerPoint) and ODF text: paragraphs become lines,
 * table cells are separated by tabs. */
typedef struct {
    GString *out;
    gboolean odf;          /* ODF: text lives in text:p / text:h */
    int      text_depth, skip, cell_depth;
} XText;

static void xt_put(XText *x, const char *s)
{
    if (x->out->len < DOC_TEXT_MAX)
        g_string_append(x->out, s);
}

/* end of a table cell: the space its last paragraph left becomes a tab */
static void xt_cell_end(XText *x)
{
    x->cell_depth--;
    while (x->out->len && x->out->str[x->out->len - 1] == ' ')
        g_string_truncate(x->out, x->out->len - 1);
    xt_put(x, "\t");
}

static void xt_start(GMarkupParseContext *ctx, const char *el,
                     const char **an, const char **av, gpointer ud,
                     GError **err)
{
    XText *x = ud;
    const char *n = lname(el);
    int i;

    (void)ctx;
    (void)err;
    if (x->skip) {
        x->skip++;
        return;
    }
    if (x->odf) {
        if (!strcmp(n, "annotation") || !strcmp(n, "tracked-changes") ||
            !strcmp(n, "note-citation")) {
            x->skip = 1;
        } else if (!strcmp(n, "note-body")) {
            xt_put(x, " [note: ");
            x->cell_depth++;               /* its paragraphs stay on this line */
        } else if (!strcmp(n, "p") || !strcmp(n, "h")) {
            x->text_depth++;
        } else if (!strcmp(n, "s") && x->text_depth) {
            int c = 1;

            for (i = 0; an[i]; i++)
                if (!strcmp(lname(an[i]), "c"))
                    c = CLAMP(atoi(av[i]), 1, 200);
            while (c--)
                xt_put(x, " ");
        } else if (!strcmp(n, "tab") && x->text_depth) {
            xt_put(x, "\t");
        } else if (!strcmp(n, "line-break")) {
            xt_put(x, "\n");
        } else if (!strcmp(n, "table-cell") || !strcmp(n, "covered-table-cell")) {
            x->cell_depth++;
        }
        return;
    }
    if (!strcmp(n, "pPr") || !strcmp(n, "rPr") || !strcmp(n, "instrText") ||
        !strcmp(n, "delText"))
        x->skip = 1;                       /* tab stops, field codes, deletions */
    else if (!strcmp(n, "t"))
        x->text_depth++;
    else if (!strcmp(n, "tab"))
        xt_put(x, "\t");
    else if (!strcmp(n, "br") || !strcmp(n, "cr"))
        xt_put(x, "\n");
    else if (!strcmp(n, "tc"))
        x->cell_depth++;
}

static void xt_end(GMarkupParseContext *ctx, const char *el, gpointer ud,
                   GError **err)
{
    XText *x = ud;
    const char *n = lname(el);

    (void)ctx;
    (void)err;
    if (x->skip) {
        x->skip--;
        return;
    }
    if (x->odf) {
        if (!strcmp(n, "p") || !strcmp(n, "h")) {
            x->text_depth--;
            xt_put(x, x->cell_depth ? " " : "\n");
        } else if (!strcmp(n, "table-cell") || !strcmp(n, "covered-table-cell")) {
            xt_cell_end(x);
        } else if (!strcmp(n, "note-body")) {
            x->cell_depth--;
            while (x->out->len && x->out->str[x->out->len - 1] == ' ')
                g_string_truncate(x->out, x->out->len - 1);
            xt_put(x, "]");
        } else if (!strcmp(n, "table-row") || !strcmp(n, "table")) {
            xt_put(x, "\n");
        } else if (!strcmp(n, "page")) {
            xt_put(x, "\n\n");
        }
        return;
    }
    if (!strcmp(n, "t")) {
        x->text_depth--;
    } else if (!strcmp(n, "p")) {
        xt_put(x, x->cell_depth ? " " : "\n");
    } else if (!strcmp(n, "tc")) {
        xt_cell_end(x);
    } else if (!strcmp(n, "tr") || !strcmp(n, "tbl")) {
        xt_put(x, "\n");
    }
}

static void xt_text(GMarkupParseContext *ctx, const char *text, gsize len,
                    gpointer ud, GError **err)
{
    XText *x = ud;
    gsize i;

    (void)ctx;
    (void)err;
    if (x->skip || x->text_depth <= 0 || x->out->len >= DOC_TEXT_MAX)
        return;
    if (!x->odf) {
        g_string_append_len(x->out, text, (gssize)len);
        return;
    }
    for (i = 0; i < len; i++) {            /* ODF collapses white space */
        char c = text[i];

        if (c == ' ' || c == '\n' || c == '\t' || c == '\r') {
            char last = x->out->len ? x->out->str[x->out->len - 1] : '\n';

            if (last != ' ' && last != '\n' && last != '\t')
                g_string_append_c(x->out, ' ');
        } else {
            g_string_append_c(x->out, c);
        }
    }
}

static const GMarkupParser XT_PARSER = { xt_start, xt_end, xt_text, NULL, NULL };

static void xml_to_text(GString *out, const char *xml, gsize len, gboolean odf)
{
    XText x = { 0 };

    x.out = out;
    x.odf = odf;
    xml_parse(xml, len, &XT_PARSER, &x);
}

/* XLSX: shared strings, then each sheet as tab-separated rows */
typedef struct {
    GString   *out;
    GPtrArray *sst;            /* shared strings, char* */
    GString   *cur;            /* text of the <si> or <c> being read */
    gboolean   sheet;          /* FALSE while reading sharedStrings.xml */
    int        text_depth, skip, col, fields;
    char       ctype[12];
} XSheet;

static int xl_col(const char *ref)             /* "AB12" -> 27 */
{
    int c = 0;

    for (; *ref >= 'A' && *ref <= 'Z' && c < 100000; ref++)
        c = c * 26 + (*ref - 'A' + 1);
    return c - 1;
}

static void xs_start(GMarkupParseContext *ctx, const char *el,
                     const char **an, const char **av, gpointer ud,
                     GError **err)
{
    XSheet *x = ud;
    const char *n = lname(el);
    int i;

    (void)ctx;
    (void)err;
    if (x->skip) {
        x->skip++;
    } else if (!strcmp(n, "rPh") || !strcmp(n, "f")) {
        x->skip = 1;                       /* phonetic runs, formulas */
    } else if (!strcmp(n, "t") || !strcmp(n, "v")) {
        x->text_depth++;
    } else if (!x->sheet) {
        if (!strcmp(n, "si"))
            g_string_truncate(x->cur, 0);
    } else if (!strcmp(n, "row")) {
        x->fields = 0;
    } else if (!strcmp(n, "c")) {
        x->ctype[0] = '\0';
        x->col = -1;
        g_string_truncate(x->cur, 0);
        for (i = 0; an[i]; i++) {
            if (!strcmp(lname(an[i]), "t"))
                g_strlcpy(x->ctype, av[i], sizeof x->ctype);
            else if (!strcmp(lname(an[i]), "r"))
                x->col = xl_col(av[i]);
        }
    }
}

static void xs_end(GMarkupParseContext *ctx, const char *el, gpointer ud,
                   GError **err)
{
    XSheet *x = ud;
    const char *n = lname(el);

    (void)ctx;
    (void)err;
    if (x->skip) {
        x->skip--;
    } else if (!strcmp(n, "t") || !strcmp(n, "v")) {
        x->text_depth--;
    } else if (!x->sheet) {
        if (!strcmp(n, "si"))
            g_ptr_array_add(x->sst, g_strdup(x->cur->str));
    } else if (!strcmp(n, "row")) {
        if (x->out->len < DOC_TEXT_MAX)
            g_string_append_c(x->out, '\n');
    } else if (!strcmp(n, "c") && x->out->len < DOC_TEXT_MAX) {
        const char *v = x->cur->str;
        char *clean, *p;
        int i;

        if (!strcmp(x->ctype, "s")) {
            guint k = (guint)strtoul(v, NULL, 10);

            v = (*v && k < x->sst->len) ? g_ptr_array_index(x->sst, k) : "";
        } else if (!strcmp(x->ctype, "b")) {
            v = !strcmp(v, "1") ? "TRUE" : "FALSE";
        }
        if (!*v)
            return;
        if (x->col < x->fields)
            x->col = x->fields;
        for (i = x->fields; i < x->col; i++)     /* empty cells before it */
            if (i > 0)
                g_string_append_c(x->out, '\t');
        if (x->col > 0)
            g_string_append_c(x->out, '\t');
        clean = g_strdup(v);
        for (p = clean; *p; p++)
            if (*p == '\t' || *p == '\n' || *p == '\r')
                *p = ' ';
        g_string_append(x->out, clean);
        g_free(clean);
        x->fields = x->col + 1;
    }
}

static void xs_text(GMarkupParseContext *ctx, const char *text, gsize len,
                    gpointer ud, GError **err)
{
    XSheet *x = ud;

    (void)ctx;
    (void)err;
    if (!x->skip && x->text_depth > 0)
        g_string_append_len(x->cur, text, (gssize)len);
}

static const GMarkupParser XS_PARSER = { xs_start, xs_end, xs_text, NULL, NULL };

/* EPUB chapters: XHTML with entities GMarkup does not know, so tags are
 * stripped by hand */
static void html_to_text(GString *out, const char *h, gsize n)
{
    static const char *const block[] = {
        "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
        "blockquote", "pre", "section", "article", "table", "ul", "ol",
        "dt", "dd", "hr", "figcaption", NULL
    };
    gboolean skip = FALSE;
    gsize i = 0;

    while (i < n && out->len < DOC_TEXT_MAX) {
        if (h[i] == '<') {
            gsize j = i + 1, k;
            gboolean closing;
            char name[16];
            const char *const *b;

            if (n - i >= 4 && !memcmp(h + i, "<!--", 4)) {
                const char *e = g_strstr_len(h + i + 4, (gssize)(n - i - 4), "-->");

                i = e ? (gsize)(e - h) + 3 : n;
                continue;
            }
            closing = j < n && h[j] == '/';
            if (closing)
                j++;
            for (k = 0; j < n && g_ascii_isalnum(h[j]) && k < sizeof name - 1; j++)
                name[k++] = g_ascii_tolower(h[j]);
            name[k] = '\0';
            while (j < n && h[j] != '>')
                j++;
            i = j + 1;
            if (!strcmp(name, "script") || !strcmp(name, "style") ||
                !strcmp(name, "head")) {
                skip = !closing;
                continue;
            }
            if (skip)
                continue;
            if (!strcmp(name, "td") || !strcmp(name, "th")) {
                if (closing) {
                    while (out->len && out->str[out->len - 1] == ' ')
                        g_string_truncate(out, out->len - 1);
                    g_string_append_c(out, '\t');
                }
                continue;
            }
            for (b = block; *b; b++)
                if (!strcmp(name, *b)) {
                    if (out->len && out->str[out->len - 1] != '\n')
                        g_string_append_c(out, '\n');
                    break;
                }
            continue;
        }
        if (skip) {
            i++;
            continue;
        }
        if (h[i] == '&') {
            static const struct { const char *ent; const char *txt; } E[] = {
                { "&amp;", "&" }, { "&lt;", "<" }, { "&gt;", ">" },
                { "&quot;", "\"" }, { "&apos;", "'" }, { "&nbsp;", " " },
                { "&#160;", " " }, { "&mdash;", "—" }, { "&ndash;", "–" },
                { "&hellip;", "…" }, { "&rsquo;", "’" }, { "&lsquo;", "‘" },
                { "&rdquo;", "”" }, { "&ldquo;", "“" },
            };
            guint e;
            gboolean hit = FALSE;

            for (e = 0; e < G_N_ELEMENTS(E); e++) {
                gsize l = strlen(E[e].ent);

                if (n - i >= l && !memcmp(h + i, E[e].ent, l)) {
                    g_string_append(out, E[e].txt);
                    i += l;
                    hit = TRUE;
                    break;
                }
            }
            if (!hit && n - i > 3 && h[i + 1] == '#') {
                char *end = NULL;
                gboolean hex = (h[i + 2] == 'x' || h[i + 2] == 'X');
                gunichar u = (gunichar)strtoul(h + i + (hex ? 3 : 2), &end, hex ? 16 : 10);

                if (end && *end == ';' && g_unichar_validate(u) && u) {
                    g_string_append_unichar(out, u);
                    i = (gsize)(end - h) + 1;
                    hit = TRUE;
                }
            }
            if (!hit)
                g_string_append_c(out, h[i++]);
            continue;
        }
        if (h[i] == '\n' || h[i] == '\r' || h[i] == '\t' || h[i] == ' ') {
            if (out->len && out->str[out->len - 1] != ' ' &&
                out->str[out->len - 1] != '\n' && out->str[out->len - 1] != '\t')
                g_string_append_c(out, ' ');
            i++;
            continue;
        }
        g_string_append_c(out, h[i++]);
    }
}

/* Text out of a ZIP-based document. NULL with *why when it is not one
 * of the known kinds or holds no text. */
static char *zip_doc_text(GBytes *b, char **kind, char **why)
{
    gsize n = 0, len = 0;
    const guchar *d = g_bytes_get_data(b, &n);
    GPtrArray *z = zip_list(d, n);
    const ZipEnt *e;
    GString *out;
    char *xml, *mt = NULL, *raw, *res;
    guint i;

    if (!z) {
        *why = g_strdup("not a readable ZIP container");
        return NULL;
    }
    out = g_string_new(NULL);
    if ((e = zip_find(z, "word/document.xml")) &&
        (xml = zip_read(d, n, e, &len))) {
        static const char *const notes[] = {
            "word/footnotes.xml", "[footnotes]",
            "word/endnotes.xml", "[endnotes]", NULL
        };

        xml_to_text(out, xml, len, FALSE);
        g_free(xml);
        for (i = 0; notes[i]; i += 2)
            if ((e = zip_find(z, notes[i])) && (xml = zip_read(d, n, e, &len))) {
                GString *t = g_string_new(NULL);
                char *tt;

                xml_to_text(t, xml, len, FALSE);
                tt = tidy_text(t->str);
                if (*tt)
                    g_string_append_printf(out, "\n\n%s\n%s", notes[i + 1], tt);
                g_free(tt);
                g_string_free(t, TRUE);
                g_free(xml);
            }
        *kind = g_strdup("Word document");
    } else if (zip_find(z, "ppt/presentation.xml")) {
        GArray *sl = zip_numbered(z, "ppt/slides/slide", ".xml");

        for (i = 0; i < sl->len; i++) {
            ZipNum *zn = &g_array_index(sl, ZipNum, i);

            g_string_append_printf(out, "%s[slide %d]\n", i ? "\n\n" : "", zn->num);
            if ((xml = zip_read(d, n, zn->e, &len))) {
                xml_to_text(out, xml, len, FALSE);
                g_free(xml);
            }
        }
        *kind = g_strdup_printf("PowerPoint, %u slide%s", sl->len,
                                sl->len == 1 ? "" : "s");
        g_array_unref(sl);
    } else if (zip_find(z, "xl/workbook.xml")) {
        GArray *sh = zip_numbered(z, "xl/worksheets/sheet", ".xml");
        XSheet x = { 0 };

        x.out = out;
        x.sst = g_ptr_array_new_with_free_func(g_free);
        x.cur = g_string_new(NULL);
        if ((e = zip_find(z, "xl/sharedStrings.xml")) &&
            (xml = zip_read(d, n, e, &len))) {
            xml_parse(xml, len, &XS_PARSER, &x);
            g_free(xml);
        }
        x.sheet = TRUE;
        for (i = 0; i < sh->len; i++) {
            ZipNum *zn = &g_array_index(sh, ZipNum, i);

            g_string_append_printf(out, "%s[sheet %d]\n", i ? "\n\n" : "", zn->num);
            if ((xml = zip_read(d, n, zn->e, &len))) {
                x.skip = x.text_depth = 0;
                xml_parse(xml, len, &XS_PARSER, &x);
                g_free(xml);
            }
        }
        *kind = g_strdup_printf("Excel workbook, %u sheet%s", sh->len,
                                sh->len == 1 ? "" : "s");
        g_ptr_array_unref(x.sst);
        g_string_free(x.cur, TRUE);
        g_array_unref(sh);
    } else if ((e = zip_find(z, "mimetype")) && (mt = zip_read(d, n, e, NULL)) &&
               g_str_has_prefix(g_strstrip(mt), "application/vnd.oasis.opendocument.") &&
               (e = zip_find(z, "content.xml")) &&
               (xml = zip_read(d, n, e, &len))) {
        const char *sub = mt + strlen("application/vnd.oasis.opendocument.");

        xml_to_text(out, xml, len, TRUE);
        g_free(xml);
        *kind = g_strdup_printf("OpenDocument %s", sub);
    } else if (mt && !strcmp(mt, "application/epub+zip")) {
        guint chapters = 0;

        for (i = 0; i < z->len; i++) {
            const ZipEnt *ch = g_ptr_array_index(z, i);
            char *low = g_ascii_strdown(ch->name, -1);

            if ((g_str_has_suffix(low, ".xhtml") || g_str_has_suffix(low, ".html") ||
                 g_str_has_suffix(low, ".htm")) &&
                (xml = zip_read(d, n, ch, &len))) {
                html_to_text(out, xml, len);
                g_string_append(out, "\n\n");
                g_free(xml);
                chapters++;
            }
            g_free(low);
        }
        *kind = g_strdup_printf("EPUB, %u part%s", chapters, chapters == 1 ? "" : "s");
    } else {
        *why = g_strdup("a ZIP archive, but no document this client can read");
        g_free(mt);
        g_string_free(out, TRUE);
        g_ptr_array_unref(z);
        return NULL;
    }
    g_free(mt);
    g_ptr_array_unref(z);
    raw = bytes_to_text(out->str, out->len);
    res = tidy_text(raw);
    g_free(raw);
    g_string_free(out, TRUE);
    if (!*res) {
        g_free(res);
        g_free(*kind);
        *kind = NULL;
        *why = g_strdup("no text found in the document");
        return NULL;
    }
    return res;
}

/* ---- older formats: external converters, LibreOffice last ---------- */

typedef struct {
    const char *exts;          /* " doc dot " */
    const char *prog;
    const char *args[6];       /* before the file name */
} Converter;

/* tried before LibreOffice: small, fast, good at what they do */
static const Converter CONVERTERS[] = {
    { " doc dot ", "antiword", { "-m", "UTF-8.txt", "-w", "0", NULL } },
    { " doc dot ", "catdoc",   { "-d", "utf-8", "-w", NULL } },
    { " ppt pps pot ", "catppt", { "-d", "utf-8", NULL } },
    { " xls xlt ", "xls2csv",  { "-d", "utf-8", NULL } },
};

/* after LibreOffice: pandoc's RTF reader drops characters after some
 * Unicode escapes, so it only stands in when LibreOffice is missing */
static const Converter LAST_RESORT =
    { " rtf docx odt epub ", "pandoc", { "--to=plain", "--wrap=none", NULL } };

/* one converter on input file `fname` in `dir`; NULL when it gave nothing */
static char *convert_with(const Converter *cv, const char *ext,
                          const char *dir, const char *fname,
                          GCancellable *cancel, char **kind, GString *tried)
{
    const char *argv[10];
    GBytes *o = NULL;
    char *w = NULL, *txt = NULL, *prog;
    guint a = 0, k;

    if (!ext_in(ext, cv->exts) || !(prog = g_find_program_in_path(cv->prog)))
        return NULL;
    g_free(prog);
    argv[a++] = cv->prog;
    for (k = 0; cv->args[k]; k++)
        argv[a++] = cv->args[k];
    argv[a++] = fname;
    argv[a] = NULL;
    if (run_tool(argv, dir, CONVERT_TIMEOUT_S, cancel, &o, &w) == 0 && o) {
        gsize on = 0;
        const char *od = g_bytes_get_data(o, &on);
        char *raw = bytes_to_text(od, on);

        txt = tidy_text(raw);
        g_free(raw);
        if (*txt) {
            *kind = g_strdup_printf("converted with %s", cv->prog);
        } else {
            g_free(txt);
            txt = NULL;
        }
    }
    if (!txt)
        g_string_append_printf(tried, "%s%s: %s", tried->len ? "; " : "",
                               cv->prog, w ? w : "no text");
    if (o)
        g_bytes_unref(o);
    g_free(w);
    return txt;
}

static char *doc_external(const char *ext, GBytes *b, GCancellable *cancel,
                          char **kind, char **why)
{
    GError *err = NULL;
    char *dir = g_dir_make_tmp("ollama-gui-doc-XXXXXX", &err);
    char *fname, *in, *txt = NULL, *prog;
    GString *tried;
    gsize n = 0;
    const char *d = g_bytes_get_data(b, &n);
    guint i;

    if (!dir) {
        *why = g_strdup(err->message);
        g_error_free(err);
        return NULL;
    }
    fname = g_strdup_printf("input.%s", *ext ? ext : "bin");
    in = g_build_filename(dir, fname, NULL);
    tried = g_string_new(NULL);
    if (!g_file_set_contents(in, d, (gssize)n, &err)) {
        g_string_append(tried, err->message);
        g_clear_error(&err);
        goto out;
    }
    for (i = 0; !txt && i < G_N_ELEMENTS(CONVERTERS); i++) {
        txt = convert_with(&CONVERTERS[i], ext, dir, fname, cancel, kind, tried);
        if (cancel && g_cancellable_is_cancelled(cancel))
            goto out;
    }

    /* LibreOffice reads nearly everything; its PDF goes through poppler.
     * Its own profile, so a LibreOffice window that is open does not
     * swallow the conversion. */
    if (!txt && ((prog = g_find_program_in_path("soffice")) ||
                 (prog = g_find_program_in_path("libreoffice")))) {
        char *prof = g_build_filename(g_get_user_cache_dir(), "ollama-gui",
                                      "lo-profile", NULL);
        char *uri, *env, *pdf, *pd = NULL, *w = NULL;
        gsize pn = 0;

        g_mkdir_with_parents(prof, 0700);
        uri = g_filename_to_uri(prof, NULL, NULL);
        env = g_strdup_printf("-env:UserInstallation=%s", uri ? uri : "");
        {
            const char *argv[] = {
                prog, env, "--headless", "--norestore", "--nologo",
                "--nolockcheck", "--nodefault", "--convert-to", "pdf",
                "--outdir", dir, fname, NULL
            };

            run_tool(argv, dir, SOFFICE_TIMEOUT_S, cancel, NULL, &w);
        }
        pdf = g_build_filename(dir, "input.pdf", NULL);
        if (g_file_get_contents(pdf, &pd, &pn, NULL)) {
            GBytes *pb = g_bytes_new_take(pd, pn);
            char *pk = NULL, *pw = NULL;

            txt = pdf_text(pb, NULL, cancel, NULL, &pk, &pw);
            if (txt)
                *kind = g_strdup_printf("converted with LibreOffice, %s",
                                        pk + strlen("PDF, "));
            else
                g_string_append_printf(tried, "%sLibreOffice: %s",
                                       tried->len ? "; " : "", pw ? pw : "no text");
            g_free(pk);
            g_free(pw);
            g_bytes_unref(pb);
        } else {
            g_string_append_printf(tried, "%sLibreOffice: %s",
                                   tried->len ? "; " : "",
                                   w ? w : "could not convert the file");
        }
        g_free(w);
        g_free(pdf);
        g_free(env);
        g_free(uri);
        g_free(prof);
        g_free(prog);
    }
    if (!txt && !(cancel && g_cancellable_is_cancelled(cancel)))
        txt = convert_with(&LAST_RESORT, ext, dir, fname, cancel, kind, tried);
out:
    if (!txt)
        *why = tried->len
            ? g_strdup(tried->str)
            : g_strdup_printf("no converter for .%s is installed — LibreOffice "
                              "reads most formats (antiword: .doc, catdoc: "
                              ".ppt/.xls, pandoc: .rtf)", *ext ? ext : "?");
    rm_tree(dir);
    g_string_free(tried, TRUE);
    g_free(in);
    g_free(fname);
    g_free(dir);
    return txt;
}

/* The text of a document; NULL with *why when there is none. Scanned
 * PDF pages are read by OCR when tesseract is installed, else put into
 * `pngs` as images (NULL text, no error, when nothing else came). *kind
 * says what the file was; `prog` (may be NULL) counts PDF pages. */
static char *doc_extract(const char *ext, DocType t, GBytes *b,
                         GCancellable *cancel, DocProgress *prog,
                         GPtrArray *pngs, char **kind, char **why)
{
    char *txt, *w = NULL;

    *kind = NULL;
    if (t == DOC_PDF)
        return pdf_text(b, pngs, cancel, prog, kind, why);
    if (t == DOC_ZIP) {
        txt = zip_doc_text(b, kind, &w);
        if (txt)
            return txt;
        if (!ext_in(ext, DOC_EXTS)) {      /* a plain .zip, a .jar, … */
            *why = w;
            return NULL;
        }
    }
    txt = doc_external(ext, b, cancel, kind, why);
    if (!txt && w) {                       /* say why the ZIP route failed too */
        char *both = g_strdup_printf("%s; %s", w, *why);

        g_free(*why);
        *why = both;
    }
    g_free(w);
    return txt;
}

/* ================================================================== */
/*  application state                                                 */
/* ================================================================== */

typedef struct App App;

/* the window: a notebook of chat tabs, each tab a complete App (its own
 * provider, model, parameters, transcript and requests) */
typedef struct {
    GtkApplication *gtkapp;
    GtkWindow      *win;
    GtkWidget      *notebook;
    GPtrArray      *apps;             /* the open tabs (App*) */
    GPtrArray      *closing;          /* closed tabs still finishing work */
    guint           tick_id;          /* the busy dots on the tabs */
    guint           serial;           /* numbers new tabs */
} Win;
typedef struct ModelsJob ModelsJob;
typedef struct SearchJob SearchJob;
typedef struct ProbeJob ProbeJob;
typedef struct AttachJob AttachJob;

typedef struct {
    char    *name;       /* basename: display and <file name="..."> */
    gboolean image;
    char    *data;       /* base64 (image) or UTF-8 text             */
    gsize    bytes;      /* size on disk                             */
    char    *kind;       /* "PDF, 12 pages" for documents, else NULL */
} Attachment;

typedef struct {
    App         *app;
    ProvRequest *req;          /* built by the worker thread */
    ProvId       prov;
    gboolean     stream;

    /* request inputs: set by start_request(), read by the worker only */
    char        *host, *model, *key;
    GenParams    gp;
    GPtrArray   *hist;         /* snapshot: refs on the (immutable) Msgs */
    CURL        *curl;         /* app->curl / app->multi, borrowed: one */
    CURLM       *multi;        /* request at a time uses them            */
    gint64       t_start;      /* monotonic us: request started */
    gint64       t_first;      /* ... first delta rendered; 0 = none yet */

    GThread     *thread;       /* joined by worker_done_idle / shutdown */
    gint         refs;         /* g_atomic: done path + one queued flush */
    gint         cancel;       /* g_atomic access */
    gboolean     cancelled;    /* worker thread only, until done */
    gboolean     truncated;    /* ended because of the output-token limit */
    ProvParser  *parser;
    GString     *pending;      /* stream line buffer */
    GString     *full;         /* body; streams keep the first ERR_BODY_CAP */
    GString     *line_txt, *line_thk;   /* per-line scratch (worker) */
    char        *error;
    gint64       in_tok, out_tok;
    long         http_code;
    char        *qkey;         /* "provider/model" the quirks belong to */
    guint        quirks;       /* quirks in force for this request */
    guint        retries;      /* auto-adapt resends so far */
    char        *tool_calls;   /* Ollama: what the model asked us to run */
    int          ctx_max_found; /* Ollama: looked up here, 0 = not looked */
    gboolean     got_text;     /* any reply or thinking text arrived */
    gboolean     conn_lost;    /* the connection broke before the end */
    int          server;       /* Ollama after a break: SERVER_* */

    /* worker -> main loop handoff, coalesced into one idle at a time */
    GMutex       q_lock;
    GString     *q_text, *q_think;
    gboolean     q_scheduled;
} Worker;

struct ModelsJob {
    App     *app;
    ProvId   id;
    char    *url;
    char   **headers;
    char    *err;
    char   **names;
    GThread *thread;
    gint     cancel;           /* g_atomic access */
};

/* Ollama only: the searches the model asked for, run off the main loop */
struct SearchJob {
    App       *app;
    char      *key;            /* ollama.com key, for the search service */
    char      *calls;          /* serialised tool_calls to run */
    GPtrArray *results;        /* Msg*, one per call, built on the thread */
    GString   *trail;          /* queries and URLs, for the transcript */
    char      *err;
    GThread   *thread;
    gint       cancel;         /* g_atomic access */
};

/* files from "Attach…", read (and converted) off the main loop */
struct AttachJob {
    App          *app;
    GPtrArray    *files;           /* GFile* */
    GPtrArray    *loaded;          /* Attachment*, filled by the thread */
    GString      *bad;             /* a line per file that failed */
    GCancellable *cancel;          /* "Clear" or closing the window */
    GThread      *thread;
    gint          file_no;         /* g_atomic: file being read, from 1 */
    DocProgress   prog;            /* its pages, for the status line */
    guint         tick_id;         /* status line updates */
};

/* "Check": is web search actually usable for this provider and model? */
struct ProbeJob {
    App      *app;
    ProvId    id;
    char     *model, *host, *key;
    char     *verdict;         /* what to show; set by the thread */
    gboolean  ok;
    GThread  *thread;
    gint      cancel;          /* g_atomic access */
};

struct App {
    GtkWindow     *win;
    Win           *w;                 /* the window and the other tabs */
    GtkWidget     *page;              /* this tab's content in the notebook */
    GtkWidget     *tab_label, *tab_busy, *tab_close;
    GtkWidget     *input_view;        /* the composer, focused on switching */
    guint          tab_no;
    gboolean       reaped;            /* closed tab, resources released */

    /* provider pad */
    GtkWidget     *prov_dd, *key_e, *host_e, *remember_cb;
    ProvId         prov_id;
    char          *keys[PROV_COUNT];
    char          *hosts[PROV_COUNT];
    char          *pmodel[PROV_COUNT];  /* last model name per provider */

    /* model + parameters */
    GtkWidget     *model_entry, *model_dd;
    GtkStringList *model_list;
    GPtrArray     *models;           /* char* */
    GtkWidget     *temp_e, *topp_e, *maxtok_e, *seed_e;
    GtkWidget     *temp_cb, *topp_cb, *maxtok_cb, *seed_cb;   /* send it? */
    GtkWidget     *think_dd, *effort_dd, *adapt_cb, *cont_cb;
    GtkWidget     *keep_e;            /* Ollama keep_alive */
    GtkWidget     *ctx_e;             /* Ollama num_ctx: auto / N / empty */
    GtkWidget     *web_cb;            /* give the model web access */
    GtkWidget     *web_label;         /* what search is available here */
    GtkWidget     *web_check_btn;
    GtkWidget     *math_cb;           /* typeset LaTeX in replies */
    GtkWidget     *md_cb;             /* format Markdown in replies */
    GtkWidget     *quirk_label, *quirk_reset;
    GHashTable    *quirks;            /* "provider/model" -> learned P_* */
    GHashTable    *caps;              /* "provider/model" -> output limit */
    GHashTable    *ctx_max;           /* "ollama/model" -> trained context */
    GHashTable    *ctx_used;          /* "ollama/model" -> largest num_ctx sent */
    gboolean       ctx_warned;        /* the "does not fit" note, this turn */
    GtkWidget     *stream_cb, *newchat_btn;
    GtkWidget     *settings_stack;    /* the two settings tabs */
    GtkTextBuffer *sys_buf;

    /* chat */
    GtkWidget     *chat_sw;           /* scrolled window holding chat_box */
    GtkWidget     *chat_box;          /* vertical list of bubbles */
    GtkAdjustment *chat_adj;
    gboolean       follow;            /* keep the view pinned to the end */
    guint          drag_scroll_id;    /* timer for mouse-select auto-scroll */
    double         drag_scroll_step;  /* px per tick (+down / -up) */
    double         drag_x, drag_y;    /* last pointer pos in chat_sw coords */
    GtkTextBuffer *input_buf;
    GtkWidget     *send_btn, *stop_btn, *spinner, *status;

    /* state */
    GPtrArray     *history;           /* Msg* */
    GString       *reply_acc;
    gboolean       busy;
    GtkWidget     *cur_box;           /* reply bubble being streamed */
    GtkWidget     *cur_anchor;        /* the thinking toggle goes after this */
    GtkTextBuffer *cur_think_buf, *cur_text_buf;   /* NULL until needed */
    gboolean       cur_has_content;   /* something was rendered into cur_box */
    GtkWidget     *wait_label;        /* "waiting…" line in cur_box, or NULL */
    guint          wait_id;           /* its elapsed-time ticker */
    gint64         t_wait;            /* monotonic us: the wait began */
    gint64         t_turn;            /* monotonic us: Send was pressed */
    guint          cont_count;        /* auto-continues for this turn */
    guint          net_retries;       /* resends after a dropped connection */
    gboolean       continuing;        /* current request is a continuation */
    guint          tool_rounds;       /* web searches run for this turn */
    Worker        *worker;
    CURL          *curl;              /* chat handles, reused so connections */
    CURLM         *multi;             /* (TCP + TLS) stay alive between turns */
    ModelsJob     *models_job;        /* model list being loaded, or NULL */
    SearchJob     *search_job;        /* searches running, or NULL */
    ProbeJob      *probe_job;         /* availability check, or NULL */
    AttachJob     *attach_job;        /* files being read, or NULL */
    GCancellable  *bg_cancel;         /* cancelled when the window closes */
    GThreadPool   *tex_pool;          /* pdflatex runs, one at a time */
    GHashTable    *tex_cache;         /* key -> TexImage, see math_key() */
    gboolean       tex_ok;            /* pdflatex usable (so far) */
    gboolean       tex_warned;        /* the "not typeset" note was shown */
    gint64         total_in, total_out, requests;
    gboolean       quiet;             /* programmatic entry updates */
    gboolean       closing;           /* window gone: idles skip the UI */
    guint          save_id;           /* debounced config save */

    /* attachments + saving */
    GPtrArray     *att;               /* Attachment*, sent with next turn */
    GtkWidget     *att_label, *att_clear_btn, *code_btn, *attach_btn;
    char          *chat_name;         /* given in "Save chat", or NULL */
    guint          chat_fmt;          /* last format picked: 0 = .md, 1 = .json */
    char          *chat_dir, *code_dir;   /* last folders saved to, or NULL */

    /* config staging (loaded before widgets exist) */
    int            cfg_provider;
    char          *cfg_model;
    double         cfg_temp, cfg_topp;
    gint64         cfg_maxtok, cfg_seed;
    gboolean       cfg_stream, cfg_remember, cfg_adapt, cfg_cont, cfg_web;
    gboolean       cfg_math, cfg_md;
    char          *cfg_page;          /* the settings tab last shown */
    gboolean       cfg_use_temp, cfg_use_topp, cfg_use_maxtok, cfg_use_seed;
    int            cfg_think, cfg_effort;
    char          *cfg_keep;
    char          *cfg_ctx;
};

static void tab_refresh(App *app);   /* a tab's label and the title */

/* ================================================================== */
/*  small UI helpers                                                  */
/* ================================================================== */

static void margins(GtkWidget *w, int m)
{
    gtk_widget_set_margin_start(w, m);
    gtk_widget_set_margin_end(w, m);
    gtk_widget_set_margin_top(w, m);
    gtk_widget_set_margin_bottom(w, m);
}

static char *buffer_text(GtkTextBuffer *b)
{
    GtkTextIter s, e;

    gtk_text_buffer_get_bounds(b, &s, &e);
    return gtk_text_buffer_get_text(b, &s, &e, FALSE);
}

static const char *current_model(App *app)
{
    return gtk_editable_get_text(GTK_EDITABLE(app->model_entry));
}

/* ------------------------------------------------------------------ */
/*  transcript: bubbles in a vertical box                             */
/* ------------------------------------------------------------------ */

static const char CHAT_CSS[] =
    ".chat { padding: 10px; }\n"
    ".chat-window { border-radius: 6px; }\n"
    ".bubble-user { background-color: alpha(#3584e4, 0.18);"
    "  border-radius: 14px 14px 4px 14px; padding: 8px 12px; }\n"
    ".bubble-asst { background-color: alpha(#808080, 0.12);"
    "  border-radius: 14px 14px 14px 4px; padding: 8px 12px; }\n"
    ".bubble-user textview, .bubble-user textview text,"
    ".bubble-asst textview, .bubble-asst textview text"
    "  { background-color: transparent; }\n"
    ".think-toggle { padding: 1px 8px; min-height: 0; font-size: smaller; }\n"
    ".think-view { font-style: italic; opacity: 0.7; }\n"
    ".caption { font-size: smaller; font-weight: bold; }\n"
    ".note { font-size: smaller; }\n"
    ".note-error { color: #c01c28; }\n"
    ".cont-marker { font-size: smaller; font-style: italic; opacity: 0.7; }\n"
    ".wait-note { font-size: smaller; font-style: italic; }\n"
    ".name-hint { font-size: smaller; }\n"
    ".composer > label { font-size: smaller; font-weight: bold; opacity: 0.75; }\n"
    ".composer-input { border-radius: 6px; }\n"
    ".composer-input textview { padding: 4px; }\n"
    ".tab-busy { color: #3584e4; font-size: 0.8em; }\n"
    "button.tab-close { min-width: 18px; min-height: 18px; padding: 0; }\n";

static void load_css(void)
{
    GtkCssProvider *p = gtk_css_provider_new();

#if GTK_CHECK_VERSION(4, 12, 0)
    gtk_css_provider_load_from_string(p, CHAT_CSS);
#else
    gtk_css_provider_load_from_data(p, CHAT_CSS, -1);
#endif
    gtk_style_context_add_provider_for_display(gdk_display_get_default(),
        GTK_STYLE_PROVIDER(p), GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
    g_object_unref(p);
}

/* follow the end unless the user has scrolled up */
static void on_adj_value(GtkAdjustment *a, gpointer data)
{
    App *app = data;

    app->follow = gtk_adjustment_get_value(a) + gtk_adjustment_get_page_size(a)
                  >= gtk_adjustment_get_upper(a) - 24.0;
}

static void on_adj_bounds(GObject *o, GParamSpec *ps, gpointer data)
{
    App *app = data;
    GtkAdjustment *a = GTK_ADJUSTMENT(o);

    (void)ps;
    if (app->follow)
        gtk_adjustment_set_value(a, gtk_adjustment_get_upper(a) -
                                    gtk_adjustment_get_page_size(a));
}

static void chat_follow(App *app)
{
    app->follow = TRUE;
    gtk_adjustment_set_value(app->chat_adj,
                             gtk_adjustment_get_upper(app->chat_adj) -
                             gtk_adjustment_get_page_size(app->chat_adj));
}

/* ------------------------------------------------------------------ */
/*  mouse drag-selection auto-scroll                                  */
/* ------------------------------------------------------------------ */

/* gtk_text_view_get_iter_at_location() without GTK's slip: in the space
 * below a paragraph's text GTK takes the line's full byte count for a
 * count of visible bytes, and on a line holding hidden Markdown it fails
 * (see md_tag; the transcript has no such space any more, this is a
 * second guard). So y is first kept within the line's band. */
static gboolean tv_iter_at(GtkTextView *tv, GtkTextIter *it, int bx, int by)
{
    GtkTextIter line;
    int top = 0, lh = 0;

    gtk_text_view_get_line_at_y(tv, &line, MAX(by, 0), &top);
    gtk_text_view_get_line_yrange(tv, &line, &top, &lh);
    if (lh > 0)            /* within the line's band, which has no space below */
        by = CLAMP(by, top, top + lh - 1);
    return gtk_text_view_get_iter_at_location(tv, it, bx, by);
}

static void drag_scroll_stop(App *app)
{
    if (app->drag_scroll_id) {
        g_source_remove(app->drag_scroll_id);
        app->drag_scroll_id = 0;
    }
    app->drag_scroll_step = 0.0;
}

/* As the outer scrolled window scrolls under a stationary mouse cursor,
 * extend the active bubble's text selection to the new character under
 * the pointer. */
static void extend_selection_at_pointer(App *app)
{
    GtkWidget *focus;
    graphene_point_t pt, tv_pt;
    GtkTextView *tv;
    GtkTextBuffer *buf;
    GtkTextIter iter;
    int bx, by;

    if (!app->win || !app->chat_sw)
        return;
    focus = gtk_window_get_focus(app->win);
    if (!focus)
        return;
    if (!GTK_IS_TEXT_VIEW(focus))
        focus = gtk_widget_get_ancestor(focus, GTK_TYPE_TEXT_VIEW);
    if (!focus || !gtk_widget_is_ancestor(focus, app->chat_box))
        return;

    pt = GRAPHENE_POINT_INIT((float)app->drag_x, (float)app->drag_y);
    if (!gtk_widget_compute_point(app->chat_sw, focus, &pt, &tv_pt))
        return;

    tv = GTK_TEXT_VIEW(focus);
    gtk_text_view_window_to_buffer_coords(tv, GTK_TEXT_WINDOW_WIDGET,
                                          (int)tv_pt.x, (int)tv_pt.y,
                                          &bx, &by);
    tv_iter_at(tv, &iter, bx, by);
    buf = gtk_text_view_get_buffer(tv);
    gtk_text_buffer_move_mark_by_name(buf, "insert", &iter);
}

static gboolean drag_scroll_tick(gpointer data)
{
    App *app = data;
    GtkAdjustment *a = app->chat_adj;
    double val, lo, hi, nv;

    if (app->closing || app->drag_scroll_step == 0.0) {
        app->drag_scroll_id = 0;
        return G_SOURCE_REMOVE;
    }
    val = gtk_adjustment_get_value(a);
    lo  = gtk_adjustment_get_lower(a);
    hi  = MAX(lo, gtk_adjustment_get_upper(a) - gtk_adjustment_get_page_size(a));
    nv  = CLAMP(val + app->drag_scroll_step, lo, hi);
    if (nv != val) {
        gtk_adjustment_set_value(a, nv);
        extend_selection_at_pointer(app);
    }
    return G_SOURCE_CONTINUE;
}

static void on_chat_motion(GtkEventControllerMotion *ctrl,
                           double x, double y, gpointer data)
{
    App *app = data;
    GdkEvent *ev = gtk_event_controller_get_current_event(
                       GTK_EVENT_CONTROLLER(ctrl));
    GdkModifierType state = ev ? gdk_event_get_modifier_state(ev) : 0;
    double h, step = 0.0;

    if (!(state & GDK_BUTTON1_MASK)) {
        drag_scroll_stop(app);
        return;
    }

    app->drag_x = x;
    app->drag_y = y;
    h = (double)gtk_widget_get_height(app->chat_sw);
    if (h <= 0.0)
        return;

    if (y > h - AUTO_SCROLL_EDGE) {
        double d = (y - (h - AUTO_SCROLL_EDGE)) / AUTO_SCROLL_EDGE;
        step = AUTO_SCROLL_SPEED * CLAMP(d, 0.05, 2.5);
    } else if (y < AUTO_SCROLL_EDGE) {
        double d = (AUTO_SCROLL_EDGE - y) / AUTO_SCROLL_EDGE;
        step = -AUTO_SCROLL_SPEED * CLAMP(d, 0.05, 2.5);
    }

    app->drag_scroll_step = step;
    if (step != 0.0 && !app->drag_scroll_id)
        app->drag_scroll_id = g_timeout_add(16, drag_scroll_tick, app);
    else if (step == 0.0)
        drag_scroll_stop(app);
}

static void on_chat_btn_released(GtkGestureClick *g, int n_press,
                                 double x, double y, gpointer data)
{
    (void)g;
    (void)n_press;
    (void)x;
    (void)y;
    drag_scroll_stop((App *)data);
}

static void chat_add(App *app, GtkWidget *w)
{
    gtk_box_append(GTK_BOX(app->chat_box), w);
    chat_follow(app);
}

static void asst_wait_end(App *app);

static void chat_clear(App *app)
{
    GtkWidget *c;

    drag_scroll_stop(app);
    asst_wait_end(app);
    while ((c = gtk_widget_get_first_child(app->chat_box)) != NULL)
        gtk_box_remove(GTK_BOX(app->chat_box), c);
    app->cur_box = NULL;
    app->cur_anchor = NULL;
    app->cur_think_buf = app->cur_text_buf = NULL;
    app->cur_has_content = FALSE;
}

static GtkWidget *wrap_label(const char *text)
{
    char *v = g_utf8_make_valid(text ? text : "", -1);
    GtkWidget *l = gtk_label_new(v);

    g_free(v);

    gtk_label_set_wrap(GTK_LABEL(l), TRUE);
    gtk_label_set_wrap_mode(GTK_LABEL(l), PANGO_WRAP_WORD_CHAR);
    gtk_label_set_xalign(GTK_LABEL(l), 0.0f);
    gtk_label_set_selectable(GTK_LABEL(l), TRUE);
    return l;
}

/* ---- a typeset formula as a paintable in the text ------------------ */

/* Rendered at 2x (or the screen's scale) and drawn at its logical size,
 * so it stays sharp on HiDPI. It keeps the LaTeX it was made from. */
#define TEX_TYPE_PAINTABLE (tex_paintable_get_type())
G_DECLARE_FINAL_TYPE(TexPaintable, tex_paintable, TEX, PAINTABLE, GObject)

struct _TexPaintable {
    GObject     parent_instance;
    GdkTexture *texture;           /* coloured, at the output resolution */
    int         width, height;     /* logical pixels */
    char       *source;            /* the formula as written, delimiters too */
};

static void tex_paintable_snapshot(GdkPaintable *p, GdkSnapshot *snapshot,
                                   double width, double height)
{
    TexPaintable *self = TEX_PAINTABLE(p);

    gtk_snapshot_append_scaled_texture(GTK_SNAPSHOT(snapshot), self->texture,
        GSK_SCALING_FILTER_TRILINEAR,
        &GRAPHENE_RECT_INIT(0.0f, 0.0f, (float)width, (float)height));
}

static int tex_paintable_width(GdkPaintable *p)
{
    return TEX_PAINTABLE(p)->width;
}

static int tex_paintable_height(GdkPaintable *p)
{
    return TEX_PAINTABLE(p)->height;
}

static GdkPaintableFlags tex_paintable_flags(GdkPaintable *p)
{
    (void)p;
    return GDK_PAINTABLE_STATIC_SIZE | GDK_PAINTABLE_STATIC_CONTENTS;
}

static void tex_paintable_iface_init(GdkPaintableInterface *iface)
{
    iface->snapshot = tex_paintable_snapshot;
    iface->get_intrinsic_width = tex_paintable_width;
    iface->get_intrinsic_height = tex_paintable_height;
    iface->get_flags = tex_paintable_flags;
}

G_DEFINE_TYPE_WITH_CODE(TexPaintable, tex_paintable, G_TYPE_OBJECT,
                        G_IMPLEMENT_INTERFACE(GDK_TYPE_PAINTABLE,
                                              tex_paintable_iface_init))

static void tex_paintable_finalize(GObject *o)
{
    TexPaintable *self = TEX_PAINTABLE(o);

    g_clear_object(&self->texture);
    g_free(self->source);
    G_OBJECT_CLASS(tex_paintable_parent_class)->finalize(o);
}

static void tex_paintable_class_init(TexPaintableClass *klass)
{
    G_OBJECT_CLASS(klass)->finalize = tex_paintable_finalize;
}

static void tex_paintable_init(TexPaintable *self)
{
    (void)self;
}

/* A typeset formula as cached: coverage only, coloured when placed. */
typedef struct {
    int     w, h;          /* pixels */
    double  over;          /* pixels per logical pixel */
    double  baseline;      /* pixels from the bottom edge up to the baseline */
    guchar *alpha;         /* w*h */
} TexImage;

static void tex_image_free(gpointer p)
{
    TexImage *t = p;

    g_free(t->alpha);
    g_free(t);
}

/* the picture in colour `fg`, at most `max_w` logical pixels wide;
 * *rise_px gets how far its bottom sits below the baseline */
static GdkPaintable *tex_paintable_new(const TexImage *img, const GdkRGBA *fg,
                                       const char *source, double max_w,
                                       double *rise_px)
{
    TexPaintable *self = g_object_new(TEX_TYPE_PAINTABLE, NULL);
    gsize n = (gsize)img->w * (gsize)img->h, i;
    guchar *px = g_malloc(n * 4);
    guint r = (guint)(CLAMP(fg->red, 0.0f, 1.0f) * 255.0f + 0.5f);
    guint g = (guint)(CLAMP(fg->green, 0.0f, 1.0f) * 255.0f + 0.5f);
    guint b = (guint)(CLAMP(fg->blue, 0.0f, 1.0f) * 255.0f + 0.5f);
    guint fa = (guint)(CLAMP(fg->alpha, 0.0f, 1.0f) * 255.0f + 0.5f);
    double lw = img->w / img->over, lh = img->h / img->over, k = 1.0;
    GBytes *bytes;

    for (i = 0; i < n; i++) {               /* premultiplied RGBA */
        guint a = (guint)img->alpha[i] * fa / 255u;

        px[4 * i]     = (guchar)(r * a / 255u);
        px[4 * i + 1] = (guchar)(g * a / 255u);
        px[4 * i + 2] = (guchar)(b * a / 255u);
        px[4 * i + 3] = (guchar)a;
    }
    bytes = g_bytes_new_take(px, n * 4);
    self->texture = gdk_memory_texture_new(img->w, img->h,
                                           GDK_MEMORY_R8G8B8A8_PREMULTIPLIED,
                                           bytes, (gsize)img->w * 4);
    g_bytes_unref(bytes);
    if (lw > max_w)                          /* too wide for the bubble */
        k = max_w / lw;
    self->width = MAX(1, (int)(lw * k + 0.5));
    self->height = MAX(1, (int)(lh * k + 0.5));
    self->source = g_strdup(source);
    if (rise_px)
        *rise_px = img->baseline / img->over * k;
    return GDK_PAINTABLE(self);
}

/* Ctrl+C / "Copy" in a bubble: the reply as it was written. Formulas
 * come back as their LaTeX, hidden Markdown markup is included, and
 * inserted decorations (bullets, rules, table grids) are left out. */
static void on_copy_with_tex(GtkTextView *tv, gpointer data)
{
    GtkTextBuffer *b = gtk_text_view_get_buffer(tv);
    GtkTextTag *deco = gtk_text_tag_table_lookup(gtk_text_buffer_get_tag_table(b),
                                                 "md-deco");
    GtkTextIter s, e, it;
    GString *out;

    (void)data;
    if (!gtk_text_buffer_get_selection_bounds(b, &s, &e))
        return;
    out = g_string_new(NULL);
    for (it = s; gtk_text_iter_compare(&it, &e) < 0;
         gtk_text_iter_forward_char(&it)) {
        gunichar c = gtk_text_iter_get_char(&it);

        if (deco && gtk_text_iter_has_tag(&it, deco))
            continue;
        if (c == 0xFFFC) {
            GdkPaintable *p = gtk_text_iter_get_paintable(&it);

            if (p && TEX_IS_PAINTABLE(p))
                g_string_append(out, TEX_PAINTABLE(p)->source);
        } else {
            g_string_append_unichar(out, c);
        }
    }
    gdk_clipboard_set_text(gtk_widget_get_clipboard(GTK_WIDGET(tv)), out->str);
    g_string_free(out, TRUE);
    g_signal_stop_emission_by_name(tv, "copy-clipboard");
}

/* the URL of a Markdown link at widget coordinates x, y, or NULL */
/* When a bubble's text or styles last changed. Its view catches up in an
 * idle, and hit-testing before that (the pointer resting on a reply that
 * is still streaming or being typeset) reads a stale line: GTK warns
 * "byte index off the end of the line". Links are looked up only once
 * the bubble has been quiet for a moment. */
#define BUF_SETTLE_MS 300

static void buf_touched(GtkTextBuffer *b)
{
    g_object_set_data(G_OBJECT(b), "md-touched",
                      GSIZE_TO_POINTER((gsize)(g_get_monotonic_time() / 1000)));
}

static void on_buf_changed(GtkTextBuffer *b, gpointer data)
{
    (void)data;
    buf_touched(b);
}

static void on_buf_tagged(GtkTextBuffer *b, GtkTextTag *t, const GtkTextIter *s,
                          const GtkTextIter *e, gpointer data)
{
    (void)t;
    (void)s;
    (void)e;
    (void)data;
    buf_touched(b);
}

static gboolean buf_settled(GtkTextBuffer *b)
{
    gsize now = (gsize)(g_get_monotonic_time() / 1000);
    gsize t = GPOINTER_TO_SIZE(g_object_get_data(G_OBJECT(b), "md-touched"));

    return now - t >= BUF_SETTLE_MS;
}

/* the link under (x, y), if any */
static const char *md_url_at(GtkTextView *tv, double x, double y)
{
    GtkTextIter it;
    GSList *tags, *l;
    const char *url = NULL;
    int bx, by;

    if (!buf_settled(gtk_text_view_get_buffer(tv)))
        return NULL;
    gtk_text_view_window_to_buffer_coords(tv, GTK_TEXT_WINDOW_WIDGET,
                                          (int)x, (int)y, &bx, &by);
    if (!tv_iter_at(tv, &it, bx, by))
        return NULL;
    tags = gtk_text_iter_get_tags(&it);
    for (l = tags; l && !url; l = l->next)
        url = g_object_get_data(G_OBJECT(l->data), "md-url");
    g_slist_free(tags);
    return url;
}

static void set_status(App *app, const char *fmt, ...) G_GNUC_PRINTF(2, 3);

/* the App a widget of the transcript belongs to (its tab) */
static App *app_of(GtkWidget *w)
{
    for (; w; w = gtk_widget_get_parent(w)) {
        App *a = g_object_get_data(G_OBJECT(w), "app");

        if (a)
            return a;
    }
    return NULL;
}

typedef struct {
    App  *app;
    char *url;
} LinkOpen;

static void link_open_done(GObject *src, GAsyncResult *res, gpointer data)
{
    LinkOpen *lo = data;
    GError *err = NULL;
    App *app = lo->app && !lo->app->closing ? lo->app : NULL;

    if (gtk_uri_launcher_launch_finish(GTK_URI_LAUNCHER(src), res, &err)) {
        if (app)
            set_status(app, "opened %s", lo->url);
    } else if (err && (g_error_matches(err, G_IO_ERROR, G_IO_ERROR_CANCELLED) ||
                       g_error_matches(err, GTK_DIALOG_ERROR,
                                       GTK_DIALOG_ERROR_DISMISSED))) {
        /* the user closed the "open with" chooser */
    } else {
        /* no portal and no browser registered with GIO: xdg-open knows
         * more ways to find one */
        const char *argv[] = { "xdg-open", lo->url, NULL };
        GError *e2 = NULL;

        if (g_spawn_async(NULL, (char **)argv, NULL,
                          G_SPAWN_SEARCH_PATH | G_SPAWN_STDOUT_TO_DEV_NULL |
                          G_SPAWN_STDERR_TO_DEV_NULL, NULL, NULL, NULL, &e2)) {
            if (app)
                set_status(app, "opened %s (with xdg-open)", lo->url);
        } else if (app) {
            set_status(app, "could not open %s: %s", lo->url,
                       err ? err->message : e2->message);
        }
        if (e2)
            g_error_free(e2);
    }
    if (err)
        g_error_free(err);
    g_free(lo->url);
    g_free(lo);
}

/* the default web browser shows `url` */
static void link_open(GtkWidget *w, const char *url)
{
    GtkUriLauncher *ul = gtk_uri_launcher_new(url);
    LinkOpen *lo = g_new0(LinkOpen, 1);

    lo->app = app_of(w);
    lo->url = g_strdup(url);
    gtk_uri_launcher_launch(ul, GTK_WINDOW(gtk_widget_get_root(w)), NULL,
                            link_open_done, lo);
    g_object_unref(ul);
}

/* where an event happened, in w's coordinates */
static gboolean event_point(GtkWidget *w, GdkEvent *ev, double *x, double *y)
{
    GtkNative *n = gtk_widget_get_native(w);
    double ex, ey, sx = 0.0, sy = 0.0;
    graphene_point_t p, q;

    if (!n || !gdk_event_get_position(ev, &ex, &ey))
        return FALSE;
    gtk_native_get_surface_transform(n, &sx, &sy);
    p = GRAPHENE_POINT_INIT((float)(ex - sx), (float)(ey - sy));
#if GTK_CHECK_VERSION(4, 12, 0)
    if (!gtk_widget_compute_point(GTK_WIDGET(n), w, &p, &q))
        return FALSE;
#else
    G_GNUC_BEGIN_IGNORE_DEPRECATIONS
    if (!gtk_widget_translate_coordinates(GTK_WIDGET(n), w, p.x, p.y, &ex, &ey))
        return FALSE;
    G_GNUC_END_IGNORE_DEPRECATIONS
    q = GRAPHENE_POINT_INIT((float)ex, (float)ey);
#endif
    *x = q.x;
    *y = q.y;
    return TRUE;
}

typedef struct {
    double   x, y;                 /* where the button went down */
    gint64   t;
    gboolean down, shift;
    gboolean sel_before;           /* a selection was there before it */
    char    *last;                 /* the link opened last, and when */
    gint64   last_t;
} ClickTrack;

static void click_track_free(gpointer p)
{
    ClickTrack *ct = p;

    g_free(ct->last);
    g_free(ct);
}

/* A click (press and release in one spot) on a link opens it. Seen in the
 * capture phase, before the text view's own gestures: as a gesture of its
 * own it lost the first click in each bubble to them (the view claims the
 * press while it takes the focus). Drags, double clicks and Shift-clicks
 * stay selections. */
static gboolean on_bubble_event(GtkEventControllerLegacy *c, GdkEvent *ev,
                                gpointer data)
{
    GtkWidget *w = gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(c));
    GdkEventType et = gdk_event_get_event_type(ev);
    GtkTextBuffer *b;
    GtkTextIter s0, s1;
    ClickTrack *ct;
    const char *url;
    double x, y;
    gint64 now = g_get_monotonic_time();

    (void)data;
    if ((et != GDK_BUTTON_PRESS && et != GDK_BUTTON_RELEASE) ||
        gdk_button_event_get_button(ev) != GDK_BUTTON_PRIMARY ||
        !event_point(w, ev, &x, &y))
        return FALSE;
    ct = g_object_get_data(G_OBJECT(w), "md-click");
    if (!ct) {
        ct = g_new0(ClickTrack, 1);
        g_object_set_data_full(G_OBJECT(w), "md-click", ct, click_track_free);
    }
    if (et == GDK_BUTTON_PRESS) {
        ct->x = x;
        ct->y = y;
        ct->t = now;
        ct->down = TRUE;
        ct->shift = (gdk_event_get_modifier_state(ev) & GDK_SHIFT_MASK) != 0;
        ct->sel_before = gtk_text_buffer_get_selection_bounds(
            gtk_text_view_get_buffer(GTK_TEXT_VIEW(w)), &s0, &s1);
        return FALSE;                      /* the view goes on as usual */
    }
    if (!ct->down)
        return FALSE;
    ct->down = FALSE;
    if (ct->shift || ABS(x - ct->x) > 5.0 || ABS(y - ct->y) > 5.0 ||
        now - ct->t > 1000000)
        return FALSE;
    b = gtk_text_view_get_buffer(GTK_TEXT_VIEW(w));
    if (!ct->sel_before && gtk_text_buffer_get_selection_bounds(b, &s0, &s1))
        return FALSE;                      /* this click selected (a double click) */
    if (!(url = md_url_at(GTK_TEXT_VIEW(w), x, y)))
        return FALSE;
    if (ct->last && !strcmp(ct->last, url) && now - ct->last_t < 700000)
        return FALSE;                      /* the second half of a double click */
    g_free(ct->last);
    ct->last = g_strdup(url);
    ct->last_t = now;
    link_open(w, url);
    return FALSE;
}

static void on_bubble_motion(GtkEventControllerMotion *m, double x, double y,
                             gpointer data)
{
    GtkWidget *w = gtk_event_controller_get_widget(GTK_EVENT_CONTROLLER(m));
    gboolean over;

    (void)data;
    if (!buf_settled(gtk_text_view_get_buffer(GTK_TEXT_VIEW(w))))
        return;                            /* keep the cursor as it is */
    over = md_url_at(GTK_TEXT_VIEW(w), x, y) != NULL;
    if (over != GPOINTER_TO_INT(g_object_get_data(G_OBJECT(w), "md-hover"))) {
        g_object_set_data(G_OBJECT(w), "md-hover", GINT_TO_POINTER(over));
        gtk_widget_set_cursor_from_name(w, over ? "pointer" : "text");
    }
}

static GtkWidget *bubble_text_view(GtkTextBuffer **buf, const char *css)
{
    GtkWidget *tv = gtk_text_view_new();
    GtkTextBuffer *b = gtk_text_view_get_buffer(GTK_TEXT_VIEW(tv));
    GtkEventController *click = gtk_event_controller_legacy_new();
    GtkEventController *motion = gtk_event_controller_motion_new();

    gtk_text_view_set_editable(GTK_TEXT_VIEW(tv), FALSE);
    gtk_text_view_set_cursor_visible(GTK_TEXT_VIEW(tv), FALSE);
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(tv), GTK_WRAP_WORD_CHAR);
    g_signal_connect(tv, "copy-clipboard", G_CALLBACK(on_copy_with_tex), NULL);
    /* tables are measured with the view's font: the buffer needs its view */
    g_object_set_data(G_OBJECT(b), "md-view", tv);
    g_signal_connect(b, "changed", G_CALLBACK(on_buf_changed), NULL);
    g_signal_connect(b, "apply-tag", G_CALLBACK(on_buf_tagged), NULL);
    g_signal_connect(b, "remove-tag", G_CALLBACK(on_buf_tagged), NULL);
    gtk_event_controller_set_propagation_phase(click, GTK_PHASE_CAPTURE);
    g_signal_connect(click, "event", G_CALLBACK(on_bubble_event), NULL);
    gtk_widget_add_controller(tv, click);
    g_signal_connect(motion, "motion", G_CALLBACK(on_bubble_motion), NULL);
    gtk_widget_add_controller(tv, motion);
    if (css)
        gtk_widget_add_css_class(tv, css);
    if (buf)
        *buf = b;
    return tv;
}

/* small bold caption at the top of a bubble ("You", model name) */
static GtkWidget *bubble_caption(const char *text)
{
    GtkWidget *cap = gtk_label_new(text);

    gtk_widget_add_css_class(cap, "caption");
    gtk_widget_add_css_class(cap, "dim-label");
    gtk_widget_set_halign(cap, GTK_ALIGN_START);
    gtk_label_set_selectable(GTK_LABEL(cap), TRUE);
    return cap;
}

/* status / error lines inside the transcript */
static void chat_note(App *app, const char *text, gboolean error)
{
    GtkWidget *l = wrap_label(text);

    gtk_widget_add_css_class(l, "note");
    gtk_widget_add_css_class(l, error ? "note-error" : "dim-label");
    gtk_widget_set_halign(l, GTK_ALIGN_START);
    chat_add(app, l);
}

static void linkify_range(GtkTextBuffer *b, const GtkTextIter *a,
                          const GtkTextIter *z);

/* your turn: a full-width tinted bubble using GtkTextView for smooth
 * mouse selection */
static void chat_add_user(App *app, const char *text, GPtrArray *att)
{
    GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    guint i;

    gtk_widget_add_css_class(box, "bubble-user");
    gtk_widget_set_halign(box, GTK_ALIGN_FILL);
    gtk_widget_set_hexpand(box, TRUE);
    gtk_box_append(GTK_BOX(box), bubble_caption("You"));
    if (text && *text) {
        GtkTextBuffer *b = NULL;
        GtkWidget *tv = bubble_text_view(&b, NULL);

        GtkTextIter a, z;

        gtk_text_buffer_set_text(b, text, -1);
        gtk_text_buffer_get_bounds(b, &a, &z);
        linkify_range(b, &a, &z);          /* web addresses you typed */
        gtk_box_append(GTK_BOX(box), tv);
    }
    if (att && att->len) {
        GString *s = g_string_new(NULL);
        GtkWidget *l;

        for (i = 0; i < att->len; i++)
            g_string_append_printf(s, "%s%s", i ? " · " : "📎 ",
                ((Attachment *)g_ptr_array_index(att, i))->name);
        l = wrap_label(s->str);
        gtk_widget_add_css_class(l, "dim-label");
        gtk_box_append(GTK_BOX(box), l);
        g_string_free(s, TRUE);
    }
    chat_add(app, box);
}

/* reply: full-width bubble */
static void asst_begin(App *app)
{
    GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    const char *model = current_model(app);
    GtkWidget *cap = bubble_caption(model && *model ? model : "assistant");

    gtk_widget_add_css_class(box, "bubble-asst");
    gtk_widget_set_halign(box, GTK_ALIGN_FILL);
    gtk_widget_set_hexpand(box, TRUE);
    gtk_box_append(GTK_BOX(box), cap);
    app->cur_box = box;
    app->cur_anchor = cap;
    app->cur_think_buf = app->cur_text_buf = NULL;
    app->cur_has_content = FALSE;
    chat_add(app, box);
}

/* ---- the reply bubble exists from the moment Send is pressed; until
 * the first delta arrives it shows how long the model has been silent -- */

static gboolean wait_tick(gpointer data)
{
    App *app = data;
    char *s;

    if (app->closing || !app->wait_label) {
        app->wait_id = 0;
        return G_SOURCE_REMOVE;
    }
    s = g_strdup_printf("waiting for the model…  %.1f s",
                        (double)(g_get_monotonic_time() - app->t_wait) / 1e6);
    gtk_label_set_text(GTK_LABEL(app->wait_label), s);
    g_free(s);
    return G_SOURCE_CONTINUE;
}

static void asst_wait_end(App *app)
{
    if (app->wait_id) {
        g_source_remove(app->wait_id);
        app->wait_id = 0;
    }
    if (app->wait_label) {
        GtkWidget *parent = gtk_widget_get_parent(app->wait_label);

        if (parent)
            gtk_box_remove(GTK_BOX(parent), app->wait_label);
        app->wait_label = NULL;
    }
}

static void asst_wait_begin(App *app)
{
    asst_wait_end(app);
    if (!app->cur_box)
        return;
    app->wait_label = gtk_label_new("waiting for the model…");
    gtk_widget_add_css_class(app->wait_label, "wait-note");
    gtk_widget_add_css_class(app->wait_label, "dim-label");
    gtk_widget_set_halign(app->wait_label, GTK_ALIGN_START);
    gtk_box_append(GTK_BOX(app->cur_box), app->wait_label);
    app->t_wait = g_get_monotonic_time();
    app->wait_id = g_timeout_add(100, wait_tick, app);
}

/* a reply bubble that never received anything is taken out again */
static void asst_drop_if_empty(App *app)
{
    asst_wait_end(app);
    if (app->cur_box && !app->cur_has_content) {
        gtk_box_remove(GTK_BOX(app->chat_box), app->cur_box);
        app->cur_box = NULL;
        app->cur_anchor = NULL;
        app->cur_think_buf = app->cur_text_buf = NULL;
    }
}

static void on_think_toggle(GtkButton *b, gpointer data)
{
    GtkRevealer *rev = data;
    gboolean show = !gtk_revealer_get_reveal_child(rev);

    gtk_revealer_set_reveal_child(rev, show);
    gtk_button_set_label(b, show ? "✕  Thinking" : "＋  Thinking");
}

/* collapsed thinking section, placed right under the caption (or under
 * the continuation marker for a continued reply) */
static void asst_think(App *app)
{
    GtkWidget *btn = gtk_button_new_with_label("＋  Thinking");
    GtkWidget *rev = gtk_revealer_new();
    GtkWidget *tv = bubble_text_view(&app->cur_think_buf, "think-view");
    GtkWidget *anchor = app->cur_anchor ? app->cur_anchor
                                        : gtk_widget_get_first_child(app->cur_box);

    gtk_widget_add_css_class(btn, "flat");
    gtk_widget_add_css_class(btn, "think-toggle");
    gtk_widget_set_halign(btn, GTK_ALIGN_START);
    gtk_revealer_set_transition_type(GTK_REVEALER(rev),
                                     GTK_REVEALER_TRANSITION_TYPE_SLIDE_DOWN);
    gtk_revealer_set_reveal_child(GTK_REVEALER(rev), FALSE);
    gtk_revealer_set_child(GTK_REVEALER(rev), tv);
    g_signal_connect(btn, "clicked", G_CALLBACK(on_think_toggle), rev);
    gtk_box_insert_child_after(GTK_BOX(app->cur_box), btn, anchor);
    gtk_box_insert_child_after(GTK_BOX(app->cur_box), rev, btn);
}

static void asst_text(App *app)
{
    gtk_box_append(GTK_BOX(app->cur_box),
                   bubble_text_view(&app->cur_text_buf, NULL));
}

static void render_finish_bubble(App *app);

/* the reply hit the token limit and is being continued: mark the seam
 * and start a fresh text (and thinking) section below it */
static void asst_continue_marker(App *app, const char *why)
{
    GtkWidget *l = gtk_label_new(why);

    render_finish_bubble(app);             /* before the buffers are let go */
    gtk_widget_add_css_class(l, "cont-marker");
    gtk_widget_add_css_class(l, "dim-label");
    gtk_widget_set_halign(l, GTK_ALIGN_START);
    gtk_box_append(GTK_BOX(app->cur_box), l);
    app->cur_anchor = l;
    app->cur_think_buf = app->cur_text_buf = NULL;
}

/* append, dropping the newlines models like to open with. The text is
 * checked first: a GtkTextBuffer refuses invalid UTF-8 with a critical.
 * The cursor (invisible in these read-only views) is moved to the start
 * when it would ride along at the end with every streamed piece: GTK then
 * asks for its position on a line whose cached layout is out of date
 * (Pango "index <= layout->length" criticals). A selection is left alone. */
static void buf_append(GtkTextBuffer *b, const char *s)
{
    GtkTextIter end, cur;
    char *fixed = NULL;

    if (gtk_text_buffer_get_char_count(b) == 0)
        while (*s == '\n' || *s == '\r')
            s++;
    if (!*s)
        return;
    if (!g_utf8_validate(s, -1, NULL))
        s = fixed = g_utf8_make_valid(s, -1);
    gtk_text_buffer_get_end_iter(b, &end);
    gtk_text_buffer_insert(b, &end, s, -1);
    gtk_text_buffer_get_iter_at_mark(b, &cur, gtk_text_buffer_get_insert(b));
    if (gtk_text_iter_is_end(&cur) && !gtk_text_buffer_get_has_selection(b)) {
        gtk_text_buffer_get_start_iter(b, &cur);
        gtk_text_buffer_place_cursor(b, &cur);
    }
    g_free(fixed);
}

/* ...and the trailing whitespace they close with */
static void buf_rstrip(GtkTextBuffer *b)
{
    GtkTextIter s, e;

    gtk_text_buffer_get_end_iter(b, &e);
    s = e;
    while (gtk_text_iter_backward_char(&s))
        if (!g_unichar_isspace(gtk_text_iter_get_char(&s))) {
            gtk_text_iter_forward_char(&s);
            break;
        }
    if (!gtk_text_iter_equal(&s, &e))
        gtk_text_buffer_delete(b, &s, &e);
}

/* ------------------------------------------------------------------ */
/*  LaTeX in replies: found here, typeset off the main loop, placed   */
/* ------------------------------------------------------------------ */

/* per text buffer: how far it has been looked at, and the code-fence
 * state at that point */
typedef struct {
    GtkTextMark *scan;
    FenceState   fence;
} MathState;

typedef struct {
    GtkTextMark *m0, *m1;          /* the formula, delimiters included */
} MathSpot;

typedef struct {
    TexBox     box;                /* what the pdflatex thread works on */
    char      *key;                /* cache key */
    gboolean   display;
    GPtrArray *spots;              /* MathSpot*: a formula may occur twice */
} MathItem;

typedef struct {
    App           *app;
    GtkTextBuffer *buf;            /* a reference: the bubble may go first */
    GPtrArray     *items;          /* MathItem* */
    GHashTable    *by_key;         /* key -> MathItem*, borrowed */
    GCancellable  *cancel;         /* app->bg_cancel */
    double         s, over;        /* pixels per PDF point; oversampling */
    gboolean       ok;
    char          *why;
} MathJob;

static gboolean is_newline(gunichar c, gpointer ud)
{
    (void)ud;
    return c == '\n';
}

static MathState *math_state(GtkTextBuffer *b)
{
    MathState *st = g_object_get_data(G_OBJECT(b), "math-state");

    if (!st) {
        GtkTextIter s;

        st = g_new0(MathState, 1);
        gtk_text_buffer_get_start_iter(b, &s);
        st->scan = gtk_text_buffer_create_mark(b, NULL, &s, TRUE);
        g_object_set_data_full(G_OBJECT(b), "math-state", st, g_free);
    }
    return st;
}

static GtkTextTag *math_tag(GtkTextBuffer *b, const char *name, int rise)
{
    GtkTextTag *t = gtk_text_tag_table_lookup(gtk_text_buffer_get_tag_table(b),
                                              name);

    if (t)
        return t;
    if (!strcmp(name, "tex-display"))        /* no space below: see md_tag */
        return gtk_text_buffer_create_tag(b, name,
                                          "justification", GTK_JUSTIFY_CENTER,
                                          "pixels-above-lines", 8, NULL);
    if (!strcmp(name, "tex-source"))
        return gtk_text_buffer_create_tag(b, name, "family", "monospace", NULL);
    return gtk_text_buffer_create_tag(b, name, "rise", rise, NULL);
}

/* Pixels per PDF point that make TeX's 10pt as large as the chat text
 * (Computer Modern runs small beside UI fonts, hence 1.1); *over is the
 * oversampling, device pixels per logical pixel. */
static double math_scale(App *app, double *over)
{
    PangoContext *pc = gtk_widget_get_pango_context(app->chat_box);
    const PangoFontDescription *fd =
        pc ? pango_context_get_font_description(pc) : NULL;
    double px = 0.0, dpi = 96.0;
    int xdpi = 0;

    g_object_get(gtk_settings_get_default(), "gtk-xft-dpi", &xdpi, NULL);
    if (xdpi > 0)
        dpi = xdpi / 1024.0;
    if (fd && pango_font_description_get_size(fd) > 0) {
        px = pango_font_description_get_size(fd) / (double)PANGO_SCALE;
        if (!pango_font_description_get_size_is_absolute(fd))
            px *= dpi / 72.0;
    }
    if (px < 8.0)
        px = 11.0 * dpi / 72.0;
    *over = MAX(2, gtk_widget_get_scale_factor(app->chat_box));
    return px / 10.0 * 1.1 * (72.27 / 72.0) * *over;
}

/* TeX is not there (or failed for a whole batch): say so once */
static void math_tex_failed(App *app, const char *why)
{
    char *p = g_find_program_in_path("pdflatex"), *note;

    if (!p)
        app->tex_ok = FALSE;               /* no more attempts this session */
    g_free(p);
    if (app->tex_warned)
        return;
    app->tex_warned = TRUE;
    note = g_strdup_printf("✕ formulas are shown as LaTeX source: %s%s",
        why ? why : "pdflatex failed",
        app->tex_ok ? ""
                    : " — install TeX Live (sudo apt install texlive-latex-base "
                      "texlive-latex-recommended), or untick \"Render LaTeX "
                      "math\" under Parameters");
    chat_note(app, note, TRUE);
    g_free(note);
}

/* a formula that is not typeset stays as its LaTeX, in monospace */
static void math_unrendered(GtkTextBuffer *b, GtkTextMark *m0, GtkTextMark *m1)
{
    GtkTextIter s, e;

    if (gtk_text_mark_get_deleted(m0) || gtk_text_mark_get_deleted(m1))
        return;
    gtk_text_buffer_get_iter_at_mark(b, &s, m0);
    gtk_text_buffer_get_iter_at_mark(b, &e, m1);
    gtk_text_buffer_apply_tag(b, math_tag(b, "tex-source", 0), &s, &e);
}

/* the LaTeX between m0 and m1 becomes the picture: a display formula
 * centred on a line of its own, an inline one lowered onto the baseline */
static void math_place(App *app, GtkTextBuffer *b, GtkTextMark *m0,
                       GtkTextMark *m1, const TexImage *img, gboolean display)
{
    GtkTextIter s, e;
    GdkPaintable *p;
    GdkRGBA fg;
    double rise_px = 0.0;
    char *src;
    int off, first, last;

    if (gtk_text_mark_get_deleted(m0) || gtk_text_mark_get_deleted(m1))
        return;
    gtk_text_buffer_get_iter_at_mark(b, &s, m0);
    gtk_text_buffer_get_iter_at_mark(b, &e, m1);
    if (gtk_text_iter_compare(&s, &e) >= 0)
        return;
    src = gtk_text_buffer_get_slice(b, &s, &e, TRUE);
    gtk_widget_get_color(app->chat_box, &fg);
    /* no wider than the transcript (bubble padding and scrollbar off),
     * else it would be cut off: such a formula is scaled down instead */
    p = tex_paintable_new(img, &fg, src,
                          MAX(160.0, gtk_widget_get_width(app->chat_sw) - 72.0),
                          &rise_px);
    gtk_text_buffer_delete(b, &s, &e);     /* s, e: both at the gap now */
    first = gtk_text_iter_get_offset(&s);
    if (display) {
        if (!gtk_text_iter_starts_line(&s))
            gtk_text_buffer_insert(b, &s, "\n", 1);
        off = gtk_text_iter_get_offset(&s);
        if (!gtk_text_iter_ends_line(&s))
            gtk_text_buffer_insert(b, &s, "\n", 1);
        last = gtk_text_iter_get_offset(&s);
    } else {
        off = last = first;
    }
    gtk_text_buffer_get_iter_at_offset(b, &s, off);
    gtk_text_buffer_insert_paintable(b, &s, p);
    /* text inserted inside a tagged range takes its tags, and the range
     * may be hidden Markdown markup: start the picture (and its line
     * breaks) clean */
    gtk_text_buffer_get_iter_at_offset(b, &s, first);
    gtk_text_buffer_get_iter_at_offset(b, &e, last + 1);
    gtk_text_buffer_remove_all_tags(b, &s, &e);
    gtk_text_buffer_get_iter_at_offset(b, &s, off);
    gtk_text_buffer_get_iter_at_offset(b, &e, off + 1);
    if (display) {
        gtk_text_buffer_apply_tag(b, math_tag(b, "tex-display", 0), &s, &e);
    } else {
        int q = (int)(rise_px * 4.0 + 0.5);    /* in quarter pixels */

        if (q > 0) {
            char name[32];

            g_snprintf(name, sizeof name, "tex-rise-%d", q);
            gtk_text_buffer_apply_tag(b, math_tag(b, name, -q * PANGO_SCALE / 4),
                                      &s, &e);
        }
    }
    g_object_unref(p);
    g_free(src);
}

static void math_item_free(gpointer p)
{
    MathItem *it = p;

    g_free(it->box.tex);
    g_free(it->box.alpha);
    g_free(it->key);
    g_ptr_array_unref(it->spots);
    g_free(it);
}

static MathJob *math_job_new(App *app, GtkTextBuffer *b, double s, double over)
{
    MathJob *j = g_new0(MathJob, 1);

    j->app = app;
    j->buf = g_object_ref(b);
    j->items = g_ptr_array_new_with_free_func(math_item_free);
    j->by_key = g_hash_table_new(g_str_hash, g_str_equal);
    j->cancel = g_object_ref(app->bg_cancel);
    j->s = s;
    j->over = over;
    return j;
}

static void math_job_free(MathJob *j)
{
    g_ptr_array_unref(j->items);
    g_hash_table_unref(j->by_key);
    g_object_unref(j->buf);
    g_object_unref(j->cancel);
    g_free(j->why);
    g_free(j);
}

/* main loop: the pictures go into the cache and into the text */
static gboolean math_job_done(gpointer data)
{
    MathJob *j = data;
    App *app = j->app;
    guint i, k;

    if (app->closing) {
        math_job_free(j);
        return G_SOURCE_REMOVE;
    }
    if (!j->ok)
        math_tex_failed(app, j->why);
    if (g_hash_table_size(app->tex_cache) > 4000)
        g_hash_table_remove_all(app->tex_cache);
    for (i = 0; i < j->items->len; i++) {
        MathItem *it = g_ptr_array_index(j->items, i);
        TexImage *img = NULL;

        if (it->box.ok) {
            img = g_new0(TexImage, 1);
            img->w = it->box.w;
            img->h = it->box.h;
            img->over = j->over;
            img->baseline = it->box.baseline;
            img->alpha = it->box.alpha;
            it->box.alpha = NULL;
            g_hash_table_replace(app->tex_cache, g_strdup(it->key), img);
        }
        for (k = 0; k < it->spots->len; k++) {
            MathSpot *sp = g_ptr_array_index(it->spots, k);

            if (img)
                math_place(app, j->buf, sp->m0, sp->m1, img, it->display);
            else
                math_unrendered(j->buf, sp->m0, sp->m1);
            gtk_text_buffer_delete_mark(j->buf, sp->m0);
            gtk_text_buffer_delete_mark(j->buf, sp->m1);
        }
    }
    math_job_free(j);
    return G_SOURCE_REMOVE;
}

/* thread pool: one pdflatex run for the whole batch */
static void math_job_run(gpointer data, gpointer user)
{
    MathJob *j = data;
    TexBox **boxes = g_new(TexBox *, j->items->len);
    guint i;

    (void)user;
    for (i = 0; i < j->items->len; i++)
        boxes[i] = &((MathItem *)g_ptr_array_index(j->items, i))->box;
    j->ok = tex_render(boxes, j->items->len, j->s, j->cancel, &j->why);
    g_free(boxes);
    g_idle_add(math_job_done, j);
}

/* ---- Markdown in the transcript ----------------------------------- */

/* The styles, made once per buffer. Colours that must work on light and
 * dark themes are the theme's text colour, dimmed, or a translucent grey.
 *
 * Space goes above paragraphs, never below (no pixels-below-lines here or
 * in any tag of the transcript). A click or drag in the space below a
 * paragraph makes GTK take the line's full byte count as a count of its
 * visible bytes; on a line holding hidden Markdown (a heading's "## ",
 * a rule's "---", a table's source) that runs off the end of the line:
 * GTK 4.14 warns, newer GTK stops the program with g_error() ("Byte index
 * N is off the end of the line", "Trace/breakpoint trap"). */
static GtkTextTag *md_tag(App *app, GtkTextBuffer *b, const char *name)
{
    static const double hscale[] = { 1.45, 1.3, 1.15, 1.05, 1.0, 1.0 };
    GtkTextTagTable *tt = gtk_text_buffer_get_tag_table(b);
    GtkTextTag *t = gtk_text_tag_table_lookup(tt, name);
    GdkRGBA fg, dim, shade = { 0.5f, 0.5f, 0.5f, 0.14f };
    int k;

    if (t)
        return t;
    gtk_widget_get_color(app->chat_box, &fg);
    dim = fg;
    dim.alpha *= 0.6f;
    t = gtk_text_buffer_create_tag(b, name, NULL);
    if (!strcmp(name, "md-hide")) {
        g_object_set(t, "invisible", TRUE, NULL);
    } else if (!strcmp(name, "md-b")) {
        g_object_set(t, "weight", PANGO_WEIGHT_BOLD, NULL);
    } else if (!strcmp(name, "md-i")) {
        g_object_set(t, "style", PANGO_STYLE_ITALIC, NULL);
    } else if (!strcmp(name, "md-s")) {
        g_object_set(t, "strikethrough", TRUE, NULL);
    } else if (!strcmp(name, "md-code")) {
        g_object_set(t, "family", "monospace", "background-rgba", &shade, NULL);
    } else if (!strcmp(name, "md-pre")) {
        g_object_set(t, "family", "monospace", "paragraph-background-rgba", &shade,
                     "left-margin", 12, "right-margin", 8, NULL);
    } else if (!strcmp(name, "md-lang")) {
        g_object_set(t, "family", "monospace", "scale", 0.8,
                     "foreground-rgba", &dim, "paragraph-background-rgba", &shade,
                     "left-margin", 12, "pixels-above-lines", 4, NULL);
    } else if (!strncmp(name, "md-h", 4) && g_ascii_isdigit(name[4])) {
        k = CLAMP(name[4] - '1', 0, 5);
        g_object_set(t, "weight", PANGO_WEIGHT_BOLD, "scale", hscale[k],
                     "pixels-above-lines", k < 3 ? 10 : 6, NULL);
    } else if (!strncmp(name, "md-li", 5)) {
        k = CLAMP(name[5] - '0', 0, MD_LIST_LEVELS - 1);
        g_object_set(t, "left-margin", 22 + 20 * k, "indent", -16, NULL);
    } else if (!strcmp(name, "md-quote")) {
        g_object_set(t, "foreground-rgba", &dim, "left-margin", 4, NULL);
    } else if (!strcmp(name, "md-quote-bar") || !strcmp(name, "md-bullet") ||
               !strcmp(name, "md-rule")) {
        g_object_set(t, "foreground-rgba", &dim, NULL);
    } else if (!strcmp(name, "md-hr")) {
        g_object_set(t, "justification", GTK_JUSTIFY_CENTER,
                     "pixels-above-lines", 6, NULL);
    } else if (!strcmp(name, "md-th")) {           /* table header */
        g_object_set(t, "weight", PANGO_WEIGHT_BOLD,
                     "paragraph-background-rgba", &shade, NULL);
    } else if (!strcmp(name, "md-tr-alt")) {       /* every other row */
        shade.alpha = 0.06f;
        g_object_set(t, "paragraph-background-rgba", &shade, NULL);
    } else if (!strcmp(name, "md-tr-top")) {
        g_object_set(t, "pixels-above-lines", 5, NULL);
    }                                      /* md-deco: a marker only */
    return t;
}

/* a link: a tag of its own, carrying the URL for the click handler */
static GtkTextTag *md_link_tag(GtkTextBuffer *b, const char *url)
{
    GdkRGBA blue = { 0.21f, 0.52f, 0.89f, 1.0f };
    GtkTextTag *t = gtk_text_tag_new(NULL);

    g_object_set(t, "foreground-rgba", &blue,
                 "underline", PANGO_UNDERLINE_SINGLE, NULL);
    g_object_set_data_full(G_OBJECT(t), "md-url", g_strdup(url), g_free);
    gtk_text_tag_table_add(gtk_text_buffer_get_tag_table(b), t);
    g_object_unref(t);                     /* the table holds it */
    return t;
}

/* web addresses in plain text (your messages; replies with Markdown off)
 * become links */
static void linkify_range(GtkTextBuffer *b, const GtkTextIter *a,
                          const GtkTextIter *z)
{
    char *t = gtk_text_buffer_get_slice(b, a, z, TRUE);
    int base = gtk_text_iter_get_offset(a);
    gsize n = strlen(t), i = 0, k;

    while (i < n) {
        char *url = NULL;

        if ((t[i] == 'h' || t[i] == 'w') && (k = md_url_start(t, 0, i, n, &url)) > i) {
            GtkTextIter s0, s1;

            gtk_text_buffer_get_iter_at_offset(b, &s0,
                base + (int)g_utf8_pointer_to_offset(t, t + i));
            gtk_text_buffer_get_iter_at_offset(b, &s1,
                base + (int)g_utf8_pointer_to_offset(t, t + k));
            gtk_text_buffer_apply_tag(b, md_link_tag(b, url), &s0, &s1);
            g_free(url);
            i = k;
        } else {
            i++;
        }
    }
    g_free(t);
}

/* the complete lines that arrived since the last call (all of it when
 * `final`), for replies shown without Markdown */
static void linkify_scan(GtkTextBuffer *b, gboolean final)
{
    GtkTextMark *m = gtk_text_buffer_get_mark(b, "link-scan");
    GtkTextIter a, z;

    if (!m) {
        gtk_text_buffer_get_start_iter(b, &a);
        m = gtk_text_buffer_create_mark(b, "link-scan", &a, TRUE);
    }
    gtk_text_buffer_get_iter_at_mark(b, &a, m);
    gtk_text_buffer_get_end_iter(b, &z);
    if (!final) {
        GtkTextIter lim = a;

        if (!gtk_text_iter_backward_find_char(&z, is_newline, NULL, &lim))
            return;
        gtk_text_iter_forward_char(&z);
    }
    if (gtk_text_iter_compare(&a, &z) >= 0)
        return;
    linkify_range(b, &a, &z);
    gtk_text_buffer_move_mark(b, m, &z);
}

/* ---- tables: laid out as text with a tab stop per column ------------
 * (An embedded widget was tried first. GTK lays anchored widgets out at
 * their minimum size, counts their height twice when it measures the
 * view, and re-lays out the line on every measure, so tables came out
 * squashed, bubbles got an empty band below them and Pango warned about
 * stale lines. Text has none of that, and selects and copies with the
 * rest of the reply.) */

#define MD_TABLE_X0     6      /* the first column's left edge, px */
#define MD_TABLE_GAP    18     /* between columns, px */
#define MD_CELL_MIN_CAP 140    /* words longer than this may be broken */

typedef struct { int s, e; const MdOp *op; } MdSpan;     /* style over plain[s,e) */
typedef struct { int start, len; } MdBreak;              /* one shown line of a cell */

typedef struct {
    char      *plain;      /* the cell as shown, without the Markdown */
    char      *markup;     /* the same as Pango markup, for measuring */
    GPtrArray *ops;        /* md_inline's findings (the spans point here) */
    GArray    *spans;      /* MdSpan */
    GArray    *brk;        /* MdBreak */
    int        nat, min;   /* widths in px: on one line / longest word */
} MdCell;

typedef struct { const MdCell *cell; int a, b, at; } MdSeg;   /* plain[a,b) at char `at` */
typedef struct { int at, end; guint row; gboolean first, last; } MdRowLine;

static MdCell *md_cell_new(const char *raw, gboolean head)
{
    MdCell *c = g_new0(MdCell, 1);
    char *cell = g_strdup(raw ? raw : ""), *mk;
    GString *p = g_string_new(NULL);
    guchar *hide;
    int *map;
    gsize n, i;
    guint q;

    g_strdelimit(cell, "\t\r\n", ' ');
    n = strlen(cell);
    hide = g_new0(guchar, n + 1);
    map = g_new(int, n + 1);
    c->ops = g_ptr_array_new_with_free_func(md_op_free);
    c->spans = g_array_new(FALSE, FALSE, sizeof(MdSpan));
    c->brk = g_array_new(FALSE, FALSE, sizeof(MdBreak));
    md_inline(cell, 0, n, NULL, c->ops);
    for (q = 0; q < c->ops->len; q++) {
        const MdOp *op = g_ptr_array_index(c->ops, q);

        if (op->kind == MD_HIDE && op->end > op->start && op->end <= n)
            memset(hide + op->start, 1, op->end - op->start);
    }
    for (i = 0; i < n; i++) {
        map[i] = (int)p->len;
        if (!hide[i])
            g_string_append_c(p, cell[i]);
    }
    map[n] = (int)p->len;
    for (q = 0; q < c->ops->len; q++) {
        const MdOp *op = g_ptr_array_index(c->ops, q);
        MdSpan sp;

        if (op->kind != MD_TAG || op->end <= op->start || op->end > n)
            continue;
        sp.s = map[op->start];
        sp.e = map[op->end];
        sp.op = op;
        if (sp.e > sp.s)
            g_array_append_val(c->spans, sp);
    }
    c->plain = g_string_free(p, FALSE);
    mk = md_cell_markup(cell);
    if (!pango_parse_markup(mk, -1, 0, NULL, NULL, NULL, NULL)) {
        g_free(mk);
        mk = g_markup_escape_text(c->plain, -1);
        g_array_set_size(c->spans, 0);
    }
    c->markup = head ? g_strconcat("<b>", mk, "</b>", NULL) : g_strdup(mk);
    g_free(mk);
    g_free(map);
    g_free(hide);
    g_free(cell);
    return c;
}

static void md_cell_free(MdCell *c)
{
    if (!c)
        return;
    g_free(c->plain);
    g_free(c->markup);
    g_array_unref(c->spans);
    g_array_unref(c->brk);
    g_ptr_array_unref(c->ops);
    g_free(c);
}

static void md_cell_measure(PangoLayout *ly, MdCell *c)
{
    pango_layout_set_markup(ly, c->markup, -1);
    pango_layout_set_width(ly, -1);
    pango_layout_get_pixel_size(ly, &c->nat, NULL);
    pango_layout_set_wrap(ly, PANGO_WRAP_WORD);
    pango_layout_set_width(ly, PANGO_SCALE);      /* one word per line */
    pango_layout_get_pixel_size(ly, &c->min, NULL);
    c->min = MIN(c->min, MD_CELL_MIN_CAP);
    c->nat = MAX(c->nat, c->min);
}

/* where the cell breaks at `w` px: what Pango would do in a label */
static void md_cell_wrap(PangoLayout *ly, MdCell *c, int w)
{
    PangoLayoutIter *it;
    GArray *starts = g_array_new(FALSE, FALSE, sizeof(int));
    const char *t;
    int n, i;

    g_array_set_size(c->brk, 0);
    pango_layout_set_markup(ly, c->markup, -1);
    pango_layout_set_wrap(ly, PANGO_WRAP_WORD_CHAR);
    pango_layout_set_width(ly, MAX(1, w) * PANGO_SCALE);
    t = pango_layout_get_text(ly);
    n = (int)strlen(c->plain);
    if (!t || strcmp(t, c->plain) != 0) {         /* not expected: one line */
        MdBreak bk = { 0, n };

        if (n)
            g_array_append_val(c->brk, bk);
        g_array_unref(starts);
        return;
    }
    it = pango_layout_get_iter(ly);
    do {
        i = pango_layout_iter_get_index(it);
        g_array_append_val(starts, i);
    } while (pango_layout_iter_next_line(it));
    pango_layout_iter_free(it);
    for (i = 0; i < (int)starts->len; i++) {
        int a = CLAMP(g_array_index(starts, int, i), 0, n);
        int e = i + 1 < (int)starts->len
                    ? CLAMP(g_array_index(starts, int, i + 1), a, n) : n;
        MdBreak bk;

        while (a < e && t[a] == ' ')
            a++;
        while (e > a && t[e - 1] == ' ')
            e--;
        bk.start = a;
        bk.len = e - a;
        if (bk.len > 0)
            g_array_append_val(c->brk, bk);
    }
    g_array_unref(starts);
}

/* The table `o` goes in at char offset `off` as text: one paragraph per
 * shown line, a tab before every cell, a tab stop per column with the
 * column's alignment. No newline after the last line: the hidden source
 * that follows ends it. Returns the number of characters inserted. */
static int md_table_insert(App *app, GtkTextBuffer *b, int off, const MdOp *o)
{
    GtkWidget *tv = g_object_get_data(G_OBJECT(b), "md-view");
    PangoLayout *ly = gtk_widget_create_pango_layout(tv ? tv : app->chat_box, NULL);
    guint nr = o->rows->len, nc = 0, r, c, i, k;
    int avail, gaps, sum_nat = 0, sum_min = 0, x, chars = 0;
    int *w, *nat, *mn;
    MdCell **cell;
    PangoTabArray *tabs;
    GtkTextTag *tabtag;
    GString *txt = g_string_new(NULL);
    GArray *segs = g_array_new(FALSE, FALSE, sizeof(MdSeg));
    GArray *rls = g_array_new(FALSE, FALSE, sizeof(MdRowLine));
    GtkTextIter s, e;

    for (r = 0; r < nr; r++)
        nc = MAX(nc, ((GPtrArray *)g_ptr_array_index(o->rows, r))->len);
    if (!nr || !nc) {
        g_object_unref(ly);
        g_string_free(txt, TRUE);
        g_array_unref(segs);
        g_array_unref(rls);
        return 0;
    }
    cell = g_new0(MdCell *, (gsize)nr * nc);
    w = g_new0(int, nc);
    nat = g_new0(int, nc);
    mn = g_new0(int, nc);
    for (r = 0; r < nr; r++) {
        GPtrArray *row = g_ptr_array_index(o->rows, r);

        for (c = 0; c < nc; c++) {
            MdCell *x1 = md_cell_new(c < row->len ? g_ptr_array_index(row, c) : "",
                                     r == 0);

            md_cell_measure(ly, x1);
            nat[c] = MAX(nat[c], x1->nat);
            mn[c] = MAX(mn[c], x1->min);
            cell[r * nc + c] = x1;
        }
    }

    /* the widths: natural if that fits, else shrunk toward the longest
     * words, the columns with most to give giving most */
    avail = MAX(200, gtk_widget_get_width(app->chat_sw) - 72) - MD_TABLE_X0 - 4;
    gaps = MD_TABLE_GAP * (int)(nc - 1);
    for (c = 0; c < nc; c++) {
        nat[c] = MAX(nat[c], MAX(mn[c], 1));
        sum_nat += nat[c];
        sum_min += mn[c];
    }
    for (c = 0; c < nc; c++) {
        if (sum_nat + gaps <= avail || sum_nat <= sum_min)
            w[c] = nat[c];
        else if (sum_min + gaps >= avail)
            w[c] = MAX(1, mn[c]);
        else
            w[c] = mn[c] + (int)((gint64)(avail - gaps - sum_min) *
                                 (nat[c] - mn[c]) / (sum_nat - sum_min));
        w[c] = MAX(1, w[c]);
    }

    tabs = pango_tab_array_new((int)nc, TRUE);
    for (c = 0, x = MD_TABLE_X0; c < nc; c++) {
        char al = (o->align && c < strlen(o->align)) ? o->align[c] : 'l';
        PangoTabAlign ta = PANGO_TAB_LEFT;
        int pos = x;

#if PANGO_VERSION_CHECK(1, 50, 0)
        if (al == 'r') {
            ta = PANGO_TAB_RIGHT;
            pos = x + w[c];
        } else if (al == 'c') {
            ta = PANGO_TAB_CENTER;
            pos = x + w[c] / 2;
        }
#else
        (void)al;
#endif
        pango_tab_array_set_tab(tabs, (int)c, ta, pos);
        x += w[c] + MD_TABLE_GAP;
    }

    for (r = 0; r < nr; r++) {
        guint nsub = 1;

        for (c = 0; c < nc; c++) {
            md_cell_wrap(ly, cell[r * nc + c], w[c]);
            nsub = MAX(nsub, cell[r * nc + c]->brk->len);
        }
        for (k = 0; k < nsub; k++) {
            MdRowLine rl;

            rl.at = chars;
            rl.row = r;
            rl.first = (k == 0);
            rl.last = (k == nsub - 1);
            for (c = 0; c < nc; c++) {
                MdCell *x1 = cell[r * nc + c];

                g_string_append_c(txt, '\t');
                chars++;
                if (k < x1->brk->len) {
                    const MdBreak *bk = &g_array_index(x1->brk, MdBreak, k);
                    MdSeg sg = { x1, bk->start, bk->start + bk->len, chars };

                    g_string_append_len(txt, x1->plain + bk->start, bk->len);
                    chars += (int)g_utf8_strlen(x1->plain + bk->start, bk->len);
                    g_array_append_val(segs, sg);
                }
            }
            rl.end = chars;
            g_array_append_val(rls, rl);
            if (!(r == nr - 1 && k == nsub - 1)) {
                g_string_append_c(txt, '\n');
                chars++;
            }
        }
    }

    gtk_text_buffer_get_iter_at_offset(b, &s, off);
    gtk_text_buffer_insert(b, &s, txt->str, (int)txt->len);
    gtk_text_buffer_get_iter_at_offset(b, &s, off);
    gtk_text_buffer_get_iter_at_offset(b, &e, off + chars);
    gtk_text_buffer_remove_all_tags(b, &s, &e);
    gtk_text_buffer_apply_tag(b, md_tag(app, b, "md-deco"), &s, &e);
    tabtag = gtk_text_buffer_create_tag(b, NULL, "tabs", tabs, NULL);
    gtk_text_buffer_apply_tag(b, tabtag, &s, &e);
    if (o->para)
        gtk_text_buffer_apply_tag(b, md_tag(app, b, o->para), &s, &e);
    for (i = 0; i < rls->len; i++) {           /* rows: header, bands, spacing */
        const MdRowLine *rl = &g_array_index(rls, MdRowLine, i);

        gtk_text_buffer_get_iter_at_offset(b, &s, off + rl->at);
        gtk_text_buffer_get_iter_at_offset(b, &e, off + rl->end);
        if (rl->row == 0)
            gtk_text_buffer_apply_tag(b, md_tag(app, b, "md-th"), &s, &e);
        else if (rl->row % 2 == 0)
            gtk_text_buffer_apply_tag(b, md_tag(app, b, "md-tr-alt"), &s, &e);
        if (rl->first)
            gtk_text_buffer_apply_tag(b, md_tag(app, b, "md-tr-top"), &s, &e);
    }
    for (i = 0; i < segs->len; i++) {          /* bold, code, links in cells */
        const MdSeg *sg = &g_array_index(segs, MdSeg, i);

        for (k = 0; k < sg->cell->spans->len; k++) {
            const MdSpan *sp = &g_array_index(sg->cell->spans, MdSpan, k);
            int a = MAX(sp->s, sg->a), z = MIN(sp->e, sg->b);
            GtkTextTag *t;

            if (z <= a)
                continue;
            t = !strcmp(sp->op->tag, "link") ? md_link_tag(b, sp->op->arg)
                                             : md_tag(app, b, sp->op->tag);
            gtk_text_buffer_get_iter_at_offset(b, &s, off + sg->at +
                (int)g_utf8_strlen(sg->cell->plain + sg->a, a - sg->a));
            gtk_text_buffer_get_iter_at_offset(b, &e, off + sg->at +
                (int)g_utf8_strlen(sg->cell->plain + sg->a, z - sg->a));
            gtk_text_buffer_apply_tag(b, t, &s, &e);
        }
    }

    pango_tab_array_free(tabs);
    for (i = 0; i < nr * nc; i++)
        md_cell_free(cell[i]);
    g_free(cell);
    g_free(w);
    g_free(nat);
    g_free(mn);
    g_string_free(txt, TRUE);
    g_array_unref(segs);
    g_array_unref(rls);
    g_object_unref(ly);
    return chars;
}

/* byte offset in the scanned text -> character offset */
static int *md_char_map(const char *t, gsize n)
{
    int *m = g_new(int, n + 1);
    gsize i;

    m[0] = 0;
    for (i = 0; i < n; i++)
        m[i + 1] = m[i] + (((guchar)t[i] & 0xC0) != 0x80);
    return m;
}

static gint md_op_desc(gconstpointer a, gconstpointer b)
{
    const MdOp *x = *(const MdOp *const *)a, *y = *(const MdOp *const *)b;

    return x->start == y->start ? 0 : x->start > y->start ? -1 : 1;
}

/* Styles and hidden markup first (they do not move the text), then the
 * insertions, last first so the offsets before them stay right. An
 * insertion inside a tagged range would take its tags, hidden ones too,
 * so it is stripped and given its own. */
static void md_apply(App *app, GtkTextBuffer *b, const int *cmap, int base,
                     GPtrArray *ops)
{
    GPtrArray *ins = g_ptr_array_new();
    GtkTextIter s, e;
    guint i;

    for (i = 0; i < ops->len; i++) {
        MdOp *o = g_ptr_array_index(ops, i);

        if (o->kind == MD_DECO || o->kind == MD_TABLE) {
            g_ptr_array_add(ins, o);
            continue;
        }
        if (o->end <= o->start)
            continue;
        gtk_text_buffer_get_iter_at_offset(b, &s, base + cmap[o->start]);
        gtk_text_buffer_get_iter_at_offset(b, &e, base + cmap[o->end]);
        if (o->kind == MD_HIDE)
            gtk_text_buffer_apply_tag(b, md_tag(app, b, "md-hide"), &s, &e);
        else if (!strcmp(o->tag, "link"))
            gtk_text_buffer_apply_tag(b, md_link_tag(b, o->arg), &s, &e);
        else
            gtk_text_buffer_apply_tag(b, md_tag(app, b, o->tag), &s, &e);
    }
    g_ptr_array_sort(ins, md_op_desc);
    for (i = 0; i < ins->len; i++) {
        MdOp *o = g_ptr_array_index(ins, i);
        int off = base + cmap[o->start], len;

        if (o->kind == MD_TABLE) {         /* inserts and styles itself */
            md_table_insert(app, b, off, o);
            continue;
        }
        gtk_text_buffer_get_iter_at_offset(b, &s, off);
        len = (int)g_utf8_strlen(o->arg, -1);
        gtk_text_buffer_insert(b, &s, o->arg, -1);
        gtk_text_buffer_get_iter_at_offset(b, &s, off);
        gtk_text_buffer_get_iter_at_offset(b, &e, off + len);
        gtk_text_buffer_remove_all_tags(b, &s, &e);
        gtk_text_buffer_apply_tag(b, md_tag(app, b, "md-deco"), &s, &e);
        gtk_text_buffer_apply_tag(b, md_tag(app, b, o->tag), &s, &e);
        if (o->para)
            gtk_text_buffer_apply_tag(b, md_tag(app, b, o->para), &s, &e);
    }
    g_ptr_array_unref(ins);
}

/* Look at what arrived since the last look: Markdown and formulas. While
 * a reply streams (`final` FALSE) only complete lines are taken; a display
 * formula or a table still open is left until it is complete. Formulas
 * in the cache are placed at once; the rest go to pdflatex as one batch.
 * The formulas are found even with math off, so that Markdown leaves
 * their * and _ alone. */
static void render_scan(App *app, GtkTextBuffer *b, gboolean final)
{
    MathState *st;
    GtkTextIter a, z, c;
    GPtrArray *marks, *ops;
    GArray *spans;
    MathJob *job = NULL;
    FenceState fs_math;
    gboolean md_on, tex_on, bol;
    char *text;
    int *cmap;
    gsize consumed;
    double s = 0.0, over = 2.0;
    int base;
    guint i;

    if (!b || app->closing)
        return;
    md_on = gtk_check_button_get_active(GTK_CHECK_BUTTON(app->md_cb));
    tex_on = gtk_check_button_get_active(GTK_CHECK_BUTTON(app->math_cb));
    if (!md_on)                            /* links without Markdown */
        linkify_scan(b, final);
    if (!md_on && !tex_on)
        return;
    st = math_state(b);
    gtk_text_buffer_get_iter_at_mark(b, &a, st->scan);
    gtk_text_buffer_get_end_iter(b, &z);
    if (gtk_text_iter_compare(&a, &z) >= 0)
        return;
    if (!final) {                          /* complete lines only */
        if (!gtk_text_iter_backward_find_char(&z, is_newline, NULL, &a))
            return;
        gtk_text_iter_forward_char(&z);
    }
    base = gtk_text_iter_get_offset(&a);
    bol = gtk_text_iter_starts_line(&a);
    text = gtk_text_buffer_get_slice(b, &a, &z, TRUE);
    cmap = md_char_map(text, strlen(text));
    fs_math = st->fence;                   /* md_find keeps the real state */
    spans = math_find(text, bol, final, &fs_math, &consumed);
    ops = g_ptr_array_new_with_free_func(md_op_free);
    md_find(text, bol, final, &st->fence, spans, &consumed, ops, md_on);
    if (!tex_on)
        g_array_set_size(spans, 0);

    /* every formula is pinned by marks before anything moves */
    gtk_text_buffer_get_iter_at_offset(b, &c, base + cmap[consumed]);
    gtk_text_buffer_move_mark(b, st->scan, &c);
    marks = g_ptr_array_new();
    for (i = 0; i < spans->len; i++) {
        MathSpan *sp = &g_array_index(spans, MathSpan, i);
        GtkTextIter s0, s1;

        gtk_text_buffer_get_iter_at_offset(b, &s0, base + cmap[sp->start]);
        gtk_text_buffer_get_iter_at_offset(b, &s1, base + cmap[sp->end]);
        g_ptr_array_add(marks, gtk_text_buffer_create_mark(b, NULL, &s0, TRUE));
        g_ptr_array_add(marks, gtk_text_buffer_create_mark(b, NULL, &s1, TRUE));
    }
    md_apply(app, b, cmap, base, ops);
    if (spans->len && app->tex_ok)
        s = math_scale(app, &over);

    for (i = 0; i < spans->len; i++) {
        MathSpan *sp = &g_array_index(spans, MathSpan, i);
        GtkTextMark *m0 = g_ptr_array_index(marks, 2 * i);
        GtkTextMark *m1 = g_ptr_array_index(marks, 2 * i + 1);
        char *body = g_strndup(text + sp->bstart, sp->bend - sp->bstart);
        gboolean queued = FALSE;

        if (!app->tex_ok) {
            math_unrendered(b, m0, m1);
            math_tex_failed(app, "pdflatex was not found");
        } else {
            char *key = g_strdup_printf("%c%.2f|%s", sp->display ? 'D' : 'I',
                                        s, body);
            TexImage *img = g_hash_table_lookup(app->tex_cache, key);

            if (img) {
                math_place(app, b, m0, m1, img, sp->display);
            } else {
                MathItem *it;

                if (!job)
                    job = math_job_new(app, b, s, over);
                it = g_hash_table_lookup(job->by_key, key);
                if (!it) {
                    char *tex = tex_wrap(body, sp->display);

                    if (tex) {
                        it = g_new0(MathItem, 1);
                        it->key = g_strdup(key);
                        it->display = sp->display;
                        it->box.tex = tex;
                        it->box.crop = sp->display;
                        it->spots = g_ptr_array_new_with_free_func(g_free);
                        g_ptr_array_add(job->items, it);
                        g_hash_table_insert(job->by_key, it->key, it);
                    }
                }
                if (it) {
                    MathSpot *spot = g_new(MathSpot, 1);

                    spot->m0 = m0;
                    spot->m1 = m1;
                    g_ptr_array_add(it->spots, spot);
                    queued = TRUE;
                } else {                   /* unsafe or empty: never typeset */
                    math_unrendered(b, m0, m1);
                }
            }
            g_free(key);
        }
        if (!queued) {
            gtk_text_buffer_delete_mark(b, m0);
            gtk_text_buffer_delete_mark(b, m1);
        }
        g_free(body);
    }
    if (job && job->items->len)
        g_thread_pool_push(app->tex_pool, job, NULL);
    else if (job)
        math_job_free(job);
    g_ptr_array_unref(marks);
    g_ptr_array_unref(ops);
    g_array_unref(spans);
    g_free(cmap);
    g_free(text);
}

/* the reply (or this part of it) is complete: whatever is left */
static void render_finish_bubble(App *app)
{
    render_scan(app, app->cur_text_buf, TRUE);
    render_scan(app, app->cur_think_buf, TRUE);
}

static void set_status(App *app, const char *fmt, ...)
{
    va_list ap;
    char *s;

    va_start(ap, fmt);
    s = g_strdup_vprintf(fmt, ap);
    va_end(ap);
    if (!g_utf8_validate(s, -1, NULL)) {
        char *v = g_utf8_make_valid(s, -1);

        g_free(s);
        s = v;
    }
    gtk_label_set_text(GTK_LABEL(app->status), s);
    g_free(s);
}

static void show_error(App *app, const char *msg)
{
    GtkAlertDialog *d = gtk_alert_dialog_new("%s", msg);

    gtk_alert_dialog_show(d, app->win);
    g_object_unref(d);
}

/* ---- GTK's settings schemas ----------------------------------------
 * GTK's own file chooser (used whenever no desktop portal is, which is
 * the normal case outside Flatpak) and its emoji chooser (Ctrl+. in a
 * text field) read GSettings schemas. When those cannot be found GLib
 * ends the program with g_error(): "Trace/breakpoint trap". That happens
 * when XDG_DATA_DIRS is set without the system's share directories (by
 * a conda, Nix, Julia or Snap environment, some remote shells) or when
 * the compiled schemas are missing. main() repairs the first; this
 * catches what is left, so the window says what to do instead. */
#define FILE_CHOOSER_SCHEMA "org.gtk.gtk4.Settings.FileChooser"
#define SCHEMA_FIX \
    "GTK's settings schemas were not found, and GTK's file chooser stops " \
    "the program without them (\"Trace/breakpoint trap\").\n\n" \
    "Fix: sudo apt install --reinstall libgtk-4-common && " \
    "sudo glib-compile-schemas /usr/share/glib-2.0/schemas\n" \
    "If you start the program from a conda/Nix/Julia environment, check " \
    "that XDG_DATA_DIRS includes /usr/share."

static gboolean gtk_schemas_ok(void)
{
    static int ok = -1;

    if (ok < 0) {
        GSettingsSchemaSource *src = g_settings_schema_source_get_default();
        GSettingsSchema *sc = src ? g_settings_schema_source_lookup(src, FILE_CHOOSER_SCHEMA,
                                                                    TRUE)
                                  : NULL;
        const char *dbg = g_getenv("GDK_DEBUG");

        /* with portals forced on, GTK's own chooser is not used */
        ok = sc != NULL || (dbg && strstr(dbg, "portals"));
        if (sc)
            g_settings_schema_unref(sc);
    }
    return ok;
}

static gboolean file_dialog_ok(App *app)
{
    if (gtk_schemas_ok())
        return TRUE;
    show_error(app, SCHEMA_FIX);
    return FALSE;
}

static void no_emoji_stop(GtkWidget *w, gpointer data)
{
    (void)data;
    g_signal_stop_emission_by_name(w, "insert-emoji");
}

/* no emoji chooser in the text fields when it would stop the program:
 * the hint hides the menu item, and Ctrl+. / Ctrl+; (which emit the
 * signal whatever the hint says) are stopped before GTK's handler */
static void no_emoji(GtkWidget *w)
{
    GtkWidget *c;

    if (GTK_IS_TEXT_VIEW(w)) {
        gtk_text_view_set_input_hints(GTK_TEXT_VIEW(w),
            gtk_text_view_get_input_hints(GTK_TEXT_VIEW(w)) | GTK_INPUT_HINT_NO_EMOJI);
        g_signal_connect(w, "insert-emoji", G_CALLBACK(no_emoji_stop), NULL);
    } else if (GTK_IS_TEXT(w)) {
        gtk_text_set_input_hints(GTK_TEXT(w),
            gtk_text_get_input_hints(GTK_TEXT(w)) | GTK_INPUT_HINT_NO_EMOJI);
        g_signal_connect(w, "insert-emoji", G_CALLBACK(no_emoji_stop), NULL);
    }
    for (c = gtk_widget_get_first_child(w); c; c = gtk_widget_get_next_sibling(c))
        no_emoji(c);
}

static double entry_double(GtkWidget *e)
{
    const char *t = gtk_editable_get_text(GTK_EDITABLE(e));

    return (t && *t) ? g_ascii_strtod(t, NULL) : 0.0;
}

static gint64 entry_ll(GtkWidget *e, gint64 dflt)
{
    const char *t = gtk_editable_get_text(GTK_EDITABLE(e));

    return (t && *t) ? g_ascii_strtoll(t, NULL, 10) : dflt;
}

static void show_text_window(App *app, const char *title, const char *text)
{
    GtkWidget *win = gtk_window_new();
    GtkWidget *sw = gtk_scrolled_window_new();
    GtkWidget *tv = gtk_text_view_new();
    GtkTextBuffer *buf = gtk_text_buffer_new(NULL);

    gtk_text_buffer_set_text(buf, text, -1);
    gtk_text_view_set_buffer(GTK_TEXT_VIEW(tv), buf);
    gtk_text_view_set_editable(GTK_TEXT_VIEW(tv), FALSE);
    gtk_text_view_set_monospace(GTK_TEXT_VIEW(tv), TRUE);
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(tv), GTK_WRAP_WORD_CHAR);
    g_object_unref(buf);
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(sw),
                                    GTK_POLICY_AUTOMATIC, GTK_POLICY_AUTOMATIC);
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(sw), tv);
    gtk_window_set_child(GTK_WINDOW(win), sw);
    gtk_window_set_title(GTK_WINDOW(win), title);
    gtk_window_set_default_size(GTK_WINDOW(win), 780, 560);
    gtk_window_set_transient_for(GTK_WINDOW(win), app->win);
    gtk_window_present(GTK_WINDOW(win));
}

/* ================================================================== */
/*  config persistence                                                */
/* ================================================================== */

static double key_dbl(GKeyFile *kf, const char *g, const char *k, double d)
{
    return g_key_file_has_key(kf, g, k, NULL)
           ? g_key_file_get_double(kf, g, k, NULL) : d;
}

static gint64 key_i64(GKeyFile *kf, const char *g, const char *k, gint64 d)
{
    return g_key_file_has_key(kf, g, k, NULL)
           ? g_key_file_get_int64(kf, g, k, NULL) : d;
}

static gboolean key_bool(GKeyFile *kf, const char *g, const char *k, gboolean d)
{
    return g_key_file_has_key(kf, g, k, NULL)
           ? g_key_file_get_boolean(kf, g, k, NULL) : d;
}

/* "provider/model" -> n as an integer key under `group` */
static void save_int_table(GKeyFile *kf, const char *group, GHashTable *t)
{
    GHashTableIter it;
    gpointer k, v;

    g_hash_table_iter_init(&it, t);
    while (g_hash_table_iter_next(&it, &k, &v))
        if (!strpbrk(k, "=[]\n"))         /* not a valid key name */
            g_key_file_set_integer(kf, group, k, (int)GPOINTER_TO_UINT(v));
}

static void load_int_table(GKeyFile *kf, const char *group, GHashTable *t,
                           guint mask)
{
    gsize n = 0, k;
    char **keys = g_key_file_get_keys(kf, group, &n, NULL);

    for (k = 0; keys && k < n; k++) {
        int raw = g_key_file_get_integer(kf, group, keys[k], NULL);
        guint v = raw > 0 ? ((guint)raw & mask) : 0;

        if (v)
            g_hash_table_replace(t, g_strdup(keys[k]), GUINT_TO_POINTER(v));
    }
    g_strfreev(keys);
}

static void config_save(App *app)
{
    GKeyFile *kf = g_key_file_new();
    char *dir = g_build_filename(g_get_user_config_dir(), "ollama-gui", NULL);
    char *path = g_build_filename(dir, "config.ini", NULL);
    gboolean remember;
    int i;

    remember = gtk_check_button_get_active(GTK_CHECK_BUTTON(app->remember_cb));
    g_free(app->pmodel[app->prov_id]);
    app->pmodel[app->prov_id] = g_strdup(current_model(app));

    g_key_file_set_integer(kf, "ui", "provider", (int)app->prov_id);
    g_key_file_set_string(kf, "ui", "model", current_model(app));
    g_key_file_set_double(kf, "gen", "temperature", entry_double(app->temp_e));
    g_key_file_set_double(kf, "gen", "top_p", entry_double(app->topp_e));
    g_key_file_set_int64(kf, "gen", "max_tokens", entry_ll(app->maxtok_e, 0));
    g_key_file_set_int64(kf, "gen", "seed", entry_ll(app->seed_e, -1));
    g_key_file_set_boolean(kf, "ui", "stream",
        gtk_check_button_get_active(GTK_CHECK_BUTTON(app->stream_cb)));
    g_key_file_set_boolean(kf, "gen", "use_temperature",
        gtk_check_button_get_active(GTK_CHECK_BUTTON(app->temp_cb)));
    g_key_file_set_boolean(kf, "gen", "use_top_p",
        gtk_check_button_get_active(GTK_CHECK_BUTTON(app->topp_cb)));
    g_key_file_set_boolean(kf, "gen", "use_max_tokens",
        gtk_check_button_get_active(GTK_CHECK_BUTTON(app->maxtok_cb)));
    g_key_file_set_boolean(kf, "gen", "use_seed",
        gtk_check_button_get_active(GTK_CHECK_BUTTON(app->seed_cb)));
    g_key_file_set_integer(kf, "gen", "thinking",
        (int)gtk_drop_down_get_selected(GTK_DROP_DOWN(app->think_dd)));
    g_key_file_set_integer(kf, "gen", "effort",
        (int)gtk_drop_down_get_selected(GTK_DROP_DOWN(app->effort_dd)));
    g_key_file_set_boolean(kf, "gen", "auto_adapt",
        gtk_check_button_get_active(GTK_CHECK_BUTTON(app->adapt_cb)));
    g_key_file_set_boolean(kf, "gen", "auto_continue",
        gtk_check_button_get_active(GTK_CHECK_BUTTON(app->cont_cb)));
    g_key_file_set_boolean(kf, "gen", "web_search",
        gtk_check_button_get_active(GTK_CHECK_BUTTON(app->web_cb)));
    g_key_file_set_boolean(kf, "ui", "render_math",
        gtk_check_button_get_active(GTK_CHECK_BUTTON(app->math_cb)));
    g_key_file_set_boolean(kf, "ui", "render_markdown",
        gtk_check_button_get_active(GTK_CHECK_BUTTON(app->md_cb)));
    if (gtk_stack_get_visible_child_name(GTK_STACK(app->settings_stack)))
        g_key_file_set_string(kf, "ui", "settings_tab",
            gtk_stack_get_visible_child_name(GTK_STACK(app->settings_stack)));
    g_key_file_set_string(kf, "ollama", "keep_alive",
        gtk_editable_get_text(GTK_EDITABLE(app->keep_e)));
    g_key_file_set_string(kf, "ollama", "num_ctx",
        gtk_editable_get_text(GTK_EDITABLE(app->ctx_e)));
    if (app->chat_dir && *app->chat_dir)
        g_key_file_set_string(kf, "ui", "chat_dir", app->chat_dir);
    if (app->code_dir && *app->code_dir)
        g_key_file_set_string(kf, "ui", "code_dir", app->code_dir);
    save_int_table(kf, "quirks", app->quirks);
    save_int_table(kf, "caps", app->caps);
    g_key_file_set_boolean(kf, "auth", "remember", remember);
    for (i = 0; i < PROV_COUNT; i++) {
        const char *nm = prov_get((ProvId)i)->id_name;

        if (app->hosts[i] && *app->hosts[i])
            g_key_file_set_string(kf, "hosts", nm, app->hosts[i]);
        if (app->pmodel[i] && *app->pmodel[i])
            g_key_file_set_string(kf, "models", nm, app->pmodel[i]);
        if (remember && app->keys[i] && *app->keys[i])
            g_key_file_set_string(kf, "keys", nm, app->keys[i]);
    }
    if (!remember)
        g_key_file_remove_group(kf, "keys", NULL);   /* purge stale keys */
    g_mkdir_with_parents(dir, 0700);
    if (g_key_file_save_to_file(kf, path, NULL))
        g_chmod(path, 0600);                         /* keep it private */
    g_key_file_free(kf);
    g_free(path);
    g_free(dir);
}

static gboolean save_timeout(gpointer data)
{
    App *app = data;

    app->save_id = 0;
    if (!app->closing)
        config_save(app);
    return G_SOURCE_REMOVE;
}

/* one disk write per burst of keystrokes instead of one per keystroke */
static void config_save_later(App *app)
{
    if (app->closing)
        return;
    if (app->save_id)
        g_source_remove(app->save_id);
    app->save_id = g_timeout_add(500, save_timeout, app);
}

static void config_load(App *app)
{
    GKeyFile *kf = g_key_file_new();
    char *path = g_build_filename(g_get_user_config_dir(),
                                  "ollama-gui", "config.ini", NULL);
    int i;

    app->cfg_provider = 0;
    app->cfg_temp = 0.8;
    app->cfg_topp = 0.9;
    app->cfg_maxtok = 16384;
    app->cfg_seed = 42;
    app->cfg_stream = TRUE;
    app->cfg_think = THINK_DEFAULT;
    app->cfg_effort = 0;
    app->cfg_remember = FALSE;
    app->cfg_adapt = TRUE;
    app->cfg_cont = TRUE;
    app->cfg_web = FALSE;
    app->cfg_math = TRUE;
    app->cfg_md = TRUE;
    app->cfg_use_temp = TRUE;
    app->cfg_use_topp = FALSE;
    app->cfg_use_maxtok = FALSE;
    app->cfg_use_seed = FALSE;
    app->cfg_keep = NULL;                  /* NULL: apply_config uses 30m */

    if (g_key_file_load_from_file(kf, path, G_KEY_FILE_NONE, NULL)) {
        app->cfg_provider = g_key_file_get_integer(kf, "ui", "provider", NULL);
        if (app->cfg_provider < 0 || app->cfg_provider >= PROV_COUNT)
            app->cfg_provider = 0;
        app->cfg_model = g_key_file_get_string(kf, "ui", "model", NULL);
        app->cfg_temp  = key_dbl(kf, "gen", "temperature", 0.8);
        app->cfg_topp  = key_dbl(kf, "gen", "top_p", 0.9);
        app->cfg_maxtok = key_i64(kf, "gen", "max_tokens", 16384);
        app->cfg_seed  = key_i64(kf, "gen", "seed", 42);
        app->cfg_stream = key_bool(kf, "ui", "stream", TRUE);
        /* older configs: ui/think boolean, and every parameter always sent */
        app->cfg_think = g_key_file_has_key(kf, "gen", "thinking", NULL)
            ? (int)key_i64(kf, "gen", "thinking", THINK_DEFAULT)
            : (key_bool(kf, "ui", "think", FALSE) ? THINK_ON : THINK_DEFAULT);
        if (app->cfg_think < THINK_DEFAULT || app->cfg_think > THINK_OFF)
            app->cfg_think = THINK_DEFAULT;
        app->cfg_effort = (int)key_i64(kf, "gen", "effort", 0);
        if (app->cfg_effort < 0 || app->cfg_effort >= (int)G_N_ELEMENTS(EFFORTS))
            app->cfg_effort = 0;
        app->cfg_adapt = key_bool(kf, "gen", "auto_adapt", TRUE);
        app->cfg_cont = key_bool(kf, "gen", "auto_continue", TRUE);
        app->cfg_web = key_bool(kf, "gen", "web_search", FALSE);
        app->cfg_math = key_bool(kf, "ui", "render_math", TRUE);
        app->cfg_md = key_bool(kf, "ui", "render_markdown", TRUE);
        app->cfg_page = g_key_file_get_string(kf, "ui", "settings_tab", NULL);
        /* a key that is present but empty means: server default */
        app->cfg_keep = g_key_file_get_string(kf, "ollama", "keep_alive", NULL);
        app->cfg_ctx = g_key_file_get_string(kf, "ollama", "num_ctx", NULL);
        app->chat_dir = g_key_file_get_string(kf, "ui", "chat_dir", NULL);
        app->code_dir = g_key_file_get_string(kf, "ui", "code_dir", NULL);
        app->cfg_use_temp = key_bool(kf, "gen", "use_temperature", TRUE);
        app->cfg_use_topp = key_bool(kf, "gen", "use_top_p", FALSE);
        /* a missing switch (old config) means: let the model run to its
         * own maximum rather than cutting it off at a small value */
        app->cfg_use_maxtok = key_bool(kf, "gen", "use_max_tokens", FALSE);
        app->cfg_use_seed = key_bool(kf, "gen", "use_seed", app->cfg_seed >= 0);
        load_int_table(kf, "quirks", app->quirks, Q_MASK);
        load_int_table(kf, "caps", app->caps, 0x7fffffffu);
        app->cfg_remember = key_bool(kf, "auth", "remember", FALSE);
        for (i = 0; i < PROV_COUNT; i++) {
            const char *nm = prov_get((ProvId)i)->id_name;

            app->keys[i]   = g_key_file_get_string(kf, "keys", nm, NULL);
            app->hosts[i]  = g_key_file_get_string(kf, "hosts", nm, NULL);
            app->pmodel[i] = g_key_file_get_string(kf, "models", nm, NULL);
        }
    }
    g_key_file_free(kf);
    g_free(path);
}

/* ------------------------------------------------------------------ */
/*  per-model parameter quirks and output-token caps                  */
/* ------------------------------------------------------------------ */

static char *quirk_key(ProvId id, const char *model)
{
    return g_strdup_printf("%s/%s", prov_get(id)->id_name, model ? model : "");
}

static guint model_quirks(App *app, ProvId id, const char *model)
{
    char *k = quirk_key(id, model);
    guint q = builtin_quirks(id, model) |
              GPOINTER_TO_UINT(g_hash_table_lookup(app->quirks, k));

    g_free(k);
    return q;
}

static guint model_cap(App *app, ProvId id, const char *model)
{
    char *k = quirk_key(id, model);
    guint c = GPOINTER_TO_UINT(g_hash_table_lookup(app->caps, k));

    g_free(k);
    return c ? c : builtin_cap(id, model);
}

static char *quirk_names(guint q)
{
    static const struct { guint bit; const char *name; } N[] = {
        { P_TEMP, "temperature" },   { P_TOPP, "top-p" },
        { P_MAXTOK, "max tokens" },  { P_SEED, "seed" },
        { P_THINK, "thinking" },     { P_EFFORT, "effort" },
        { P_NO_OFF, "thinking off" },
        { P_LEGACY, "adaptive thinking (budget used)" },
        { P_MCT, "max_tokens (max_completion_tokens used)" },
        { P_NODISPLAY, "thinking display" },
        { P_WEBSRCH, "web search" },
    };
    GString *s = g_string_new(NULL);
    guint i;

    for (i = 0; i < G_N_ELEMENTS(N); i++)
        if (q & N[i].bit)
            g_string_append_printf(s, "%s%s", s->len ? " · " : "", N[i].name);
    return g_string_free(s, FALSE);
}

static void quirks_refresh(App *app)
{
    const char *model = current_model(app);
    guint q = model_quirks(app, app->prov_id, model);
    guint cap = model_cap(app, app->prov_id, model);
    char *k = quirk_key(app->prov_id, model);
    GString *s = g_string_new(NULL);

    if (q) {
        char *names = quirk_names(q);

        g_string_append_printf(s, "Not sent / adapted for this model: %s",
                               names);
        g_free(names);
    }
    if (cap)
        g_string_append_printf(s, "%sOutput limit for this model: %u tokens",
                               s->len ? "\n" : "", cap);
    gtk_label_set_text(GTK_LABEL(app->quirk_label), s->str);
    gtk_widget_set_visible(app->quirk_label, s->len > 0);
    gtk_widget_set_visible(app->quirk_reset,
                           g_hash_table_contains(app->quirks, k) ||
                           g_hash_table_contains(app->caps, k));
    g_string_free(s, TRUE);
    g_free(k);
}

/* one line under the tick box: which mechanism this provider uses, or
 * what is missing before it can search */
static void web_refresh(App *app)
{
    const char *model = current_model(app);
    const char *key = gtk_editable_get_text(GTK_EDITABLE(app->key_e));
    guint q = model_quirks(app, app->prov_id, model);
    WebState st = web_search_state(app->prov_id, model, key, q);
    gboolean on = gtk_check_button_get_active(GTK_CHECK_BUTTON(app->web_cb));
    const char *txt = "";
    gboolean bad = TRUE;

    switch (st) {
    case WEB_OK:
        bad = FALSE;
        switch (app->prov_id) {
        case PROV_GOOGLE:
            txt = "Gemini: the google_search tool, run by Google inside "
                  "the same request.";
            break;
        case PROV_ANTHROPIC:
            txt = "Claude: the web_search server tool (max 5 searches a "
                  "turn). Your organisation must have web search enabled "
                  "in the Console.";
            break;
        case PROV_OPENAI:
            txt = "OpenAI search model: web_search_options. These models "
                  "always search before answering.";
            break;
        default:
            txt = "Ollama does not search itself: this client runs "
                  "web_search / web_fetch against ollama.com with the key "
                  "above, then asks the model again.";
            break;
        }
        break;
    case WEB_NEEDS_KEY:
        txt = "Needs an ollama.com API key in the pad above (a free "
              "account) — that is what runs the searches, not the local "
              "server.";
        break;
    case WEB_MODEL:
        txt = "/chat/completions can only search on OpenAI's search "
              "models (gpt-5-search-api). Not sent for this model.";
        break;
    case WEB_LEARNED:
        txt = "This API refused the search tool for this model; it is no "
              "longer sent. Reset below to try again.";
        break;
    }
    gtk_label_set_text(GTK_LABEL(app->web_label), txt);
    gtk_widget_set_visible(app->web_label, on);
    if (bad)
        gtk_widget_add_css_class(app->web_label, "note-error");
    else
        gtk_widget_remove_css_class(app->web_label, "note-error");
    gtk_widget_set_sensitive(app->web_check_btn,
                             on && app->prov_id == PROV_OLLAMA &&
                             !app->probe_job);
}

static void quirks_learn(App *app, const char *key, guint add)
{
    guint old = GPOINTER_TO_UINT(g_hash_table_lookup(app->quirks, key));

    g_hash_table_replace(app->quirks, g_strdup(key),
                         GUINT_TO_POINTER((old | add) & Q_MASK));
    quirks_refresh(app);
    web_refresh(app);
    config_save(app);
}

static void caps_learn(App *app, const char *key, guint cap)
{
    g_hash_table_replace(app->caps, g_strdup(key), GUINT_TO_POINTER(cap));
    quirks_refresh(app);
    config_save(app);
}

/* the Context field: "auto" (or anything unreadable) -> -1, empty -> 0
 * (Ollama's own default), "32768" or "32k" -> that many tokens */
static int ctx_setting(const char *t)
{
    char *s = g_strstrip(g_strdup(t ? t : "")), *end = NULL;
    gint64 v;
    int r = -1;

    if (!*s) {
        r = 0;
    } else if (g_ascii_isdigit(*s)) {
        v = g_ascii_strtoll(s, &end, 10);
        if (end && (*end == 'k' || *end == 'K'))
            v *= 1024, end++;
        if (end && !*end && v >= 256 && v <= 16 * 1024 * 1024)
            r = (int)v;
    }
    g_free(s);
    return r;
}

static void gen_params(App *app, const char *model, GenParams *gp)
{
    guint t = gtk_drop_down_get_selected(GTK_DROP_DOWN(app->think_dd));
    guint e = gtk_drop_down_get_selected(GTK_DROP_DOWN(app->effort_dd));

    memset(gp, 0, sizeof *gp);
    gp->use_temp   = gtk_check_button_get_active(GTK_CHECK_BUTTON(app->temp_cb));
    gp->use_topp   = gtk_check_button_get_active(GTK_CHECK_BUTTON(app->topp_cb));
    gp->use_maxtok = gtk_check_button_get_active(GTK_CHECK_BUTTON(app->maxtok_cb));
    gp->use_seed   = gtk_check_button_get_active(GTK_CHECK_BUTTON(app->seed_cb));
    gp->temp       = entry_double(app->temp_e);
    gp->top_p      = entry_double(app->topp_e);
    gp->max_tokens = (int)entry_ll(app->maxtok_e, 0);
    gp->max_cap    = (int)model_cap(app, app->prov_id, model);
    gp->seed       = entry_ll(app->seed_e, -1);
    gp->think      = (t <= THINK_OFF) ? (int)t : THINK_DEFAULT;
    gp->effort     = (e < G_N_ELEMENTS(EFFORTS)) ? EFFORTS[e] : NULL;
    gp->quirks     = model_quirks(app, app->prov_id, model);
    /* the tick box is an intent; only send a tool the request can carry */
    gp->web_search =
        gtk_check_button_get_active(GTK_CHECK_BUTTON(app->web_cb)) &&
        web_search_state(app->prov_id, model,
                         gtk_editable_get_text(GTK_EDITABLE(app->key_e)),
                         gp->quirks) == WEB_OK;
    g_strlcpy(gp->keep_alive,
              gtk_editable_get_text(GTK_EDITABLE(app->keep_e)),
              sizeof gp->keep_alive);
    g_strstrip(gp->keep_alive);
    gp->num_ctx = ctx_setting(gtk_editable_get_text(GTK_EDITABLE(app->ctx_e)));
    {
        char *k = quirk_key(app->prov_id, model);

        gp->ctx_floor = GPOINTER_TO_INT(g_hash_table_lookup(app->ctx_used, k));
        gp->ctx_max = GPOINTER_TO_INT(g_hash_table_lookup(app->ctx_max, k));
        g_free(k);
    }
}

/* gtk_editable_set_text() deletes, then inserts, emitting "changed" for
 * each step. The delete step used to run on_key_changed/on_host_changed,
 * which freed app->keys[id] / app->hosts[id] -- the very string still
 * being inserted (use-after-free) -- and could save a blank key. Copy
 * first and keep the handlers quiet while the entries are refilled. */
static void provider_apply(App *app)
{
    guint i = gtk_drop_down_get_selected(GTK_DROP_DOWN(app->prov_dd));
    ProvId id = (i == GTK_INVALID_LIST_POSITION || (int)i >= PROV_COUNT)
                ? PROV_OLLAMA : (ProvId)i;
    ProvId old = app->prov_id;
    char *key = g_strdup(app->keys[id] ? app->keys[id] : "");
    char *host = g_strdup((app->hosts[id] && *app->hosts[id])
                          ? app->hosts[id] : prov_get(id)->default_host);
    char *model = NULL;

    if (id != old) {   /* the model name and the listed models belong to the old one */
        guint cnt = g_list_model_get_n_items(G_LIST_MODEL(app->model_list));

        g_free(app->pmodel[old]);
        app->pmodel[old] = g_strdup(current_model(app));
        g_ptr_array_set_size(app->models, 0);
        if (cnt)
            gtk_string_list_splice(app->model_list, 0, cnt, NULL);
        model = g_strdup(app->pmodel[id] ? app->pmodel[id]
                                         : prov_get(id)->default_model);
    }
    app->prov_id = id;
    app->quiet = TRUE;
    gtk_editable_set_text(GTK_EDITABLE(app->key_e), key);
    gtk_editable_set_text(GTK_EDITABLE(app->host_e), host);
    app->quiet = FALSE;
    if (model) {
        gtk_editable_set_text(GTK_EDITABLE(app->model_entry), model);
        g_free(model);
    }
    /* the Ollama row is not keyless any more: the chat needs no key, but
     * ollama.com's search service does, so the field stays usable and
     * only its meaning changes. It is never sent to the local server. */
    /* key_e is a GtkPasswordEntry: not a GtkEntry, and its placeholder
     * is a property with no setter of its own */
    g_object_set(app->key_e, "placeholder-text",
        id == PROV_OLLAMA ? "ollama.com key — web search only" : "API key",
        NULL);
    gtk_widget_set_tooltip_text(app->key_e, id == PROV_OLLAMA
        ? "Only used to run web searches against ollama.com. It is never "
          "sent to your local Ollama server."
        : "The provider's API key.");
    gtk_widget_set_sensitive(app->keep_e, id == PROV_OLLAMA);
    gtk_widget_set_sensitive(app->ctx_e, id == PROV_OLLAMA);
    set_status(app, "Provider: %s", prov_get(id)->label);
    quirks_refresh(app);
    web_refresh(app);
    tab_refresh(app);
    g_free(key);
    g_free(host);
}

static void apply_config(App *app)
{
    char buf[32];
    const char *m;

    /* pre-set the provider so provider_apply() sees no switch and does
     * not file the (still empty) model entry under the wrong provider */
    app->prov_id = (ProvId)app->cfg_provider;
    gtk_drop_down_set_selected(GTK_DROP_DOWN(app->prov_dd),
                               (guint)app->cfg_provider);
    provider_apply(app);                       /* also for the no-change case */
    m = app->pmodel[app->prov_id];
    if ((!m || !*m) && app->cfg_model && *app->cfg_model)
        m = app->cfg_model;                    /* older configs */
    if (m && *m)
        gtk_editable_set_text(GTK_EDITABLE(app->model_entry), m);
    g_free(app->cfg_model);
    app->cfg_model = NULL;
    g_snprintf(buf, sizeof buf, "%.2f", app->cfg_temp);
    gtk_editable_set_text(GTK_EDITABLE(app->temp_e), buf);
    g_snprintf(buf, sizeof buf, "%.2f", app->cfg_topp);
    gtk_editable_set_text(GTK_EDITABLE(app->topp_e), buf);
    g_snprintf(buf, sizeof buf, "%lld", (long long)app->cfg_maxtok);
    gtk_editable_set_text(GTK_EDITABLE(app->maxtok_e), buf);
    g_snprintf(buf, sizeof buf, "%lld", (long long)app->cfg_seed);
    gtk_editable_set_text(GTK_EDITABLE(app->seed_e), buf);
    gtk_check_button_set_active(GTK_CHECK_BUTTON(app->stream_cb), app->cfg_stream);
    gtk_check_button_set_active(GTK_CHECK_BUTTON(app->temp_cb), app->cfg_use_temp);
    gtk_check_button_set_active(GTK_CHECK_BUTTON(app->topp_cb), app->cfg_use_topp);
    gtk_check_button_set_active(GTK_CHECK_BUTTON(app->maxtok_cb),
                                app->cfg_use_maxtok);
    gtk_check_button_set_active(GTK_CHECK_BUTTON(app->seed_cb), app->cfg_use_seed);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(app->think_dd), (guint)app->cfg_think);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(app->effort_dd),
                               (guint)app->cfg_effort);
    gtk_check_button_set_active(GTK_CHECK_BUTTON(app->adapt_cb), app->cfg_adapt);
    gtk_check_button_set_active(GTK_CHECK_BUTTON(app->cont_cb), app->cfg_cont);
    gtk_check_button_set_active(GTK_CHECK_BUTTON(app->web_cb), app->cfg_web);
    gtk_check_button_set_active(GTK_CHECK_BUTTON(app->math_cb), app->cfg_math);
    gtk_check_button_set_active(GTK_CHECK_BUTTON(app->md_cb), app->cfg_md);
    if (app->cfg_page &&
        gtk_stack_get_child_by_name(GTK_STACK(app->settings_stack), app->cfg_page))
        gtk_stack_set_visible_child_name(GTK_STACK(app->settings_stack),
                                         app->cfg_page);
    g_free(app->cfg_page);
    app->cfg_page = NULL;
    gtk_editable_set_text(GTK_EDITABLE(app->keep_e),
                          app->cfg_keep ? app->cfg_keep : "30m");
    g_free(app->cfg_keep);
    app->cfg_keep = NULL;
    gtk_editable_set_text(GTK_EDITABLE(app->ctx_e),          /* NULL: auto */
                          app->cfg_ctx ? app->cfg_ctx : "auto");
    g_free(app->cfg_ctx);
    app->cfg_ctx = NULL;
    quirks_refresh(app);
    web_refresh(app);
    gtk_check_button_set_active(GTK_CHECK_BUTTON(app->remember_cb),
                                app->cfg_remember);
}

/* keep history[0] in sync with the system-prompt buffer */
static void sync_system(App *app)
{
    char *sys = buffer_text(app->sys_buf);
    Msg *first = app->history->len ? g_ptr_array_index(app->history, 0) : NULL;
    gboolean had = first && !g_strcmp0(first->role, "system");

    if (had) {
        if (!sys || !*sys) {
            g_ptr_array_remove_index(app->history, 0);
        } else if (g_strcmp0(first->text, sys)) {
            /* a running request may still be reading the old entry */
            g_ptr_array_index(app->history, 0) = msg_new("system", sys);
            msg_unref(first);
        }
    } else if (sys && *sys) {
        g_ptr_array_insert(app->history, 0, msg_new("system", sys));
    }
    g_free(sys);
}

/* ================================================================== */
/*  attachments                                                       */
/* ================================================================== */

#define ATT_IMG_MAX ((gsize)100u * 1024u * 1024u)   /* 100 MiB per image     */
#define ATT_TXT_MAX ((gsize)64u  * 1024u * 1024u)   /* 64 MiB per text file  */
#define ATT_DOC_MAX ((gsize)200u * 1024u * 1024u)   /* 200 MiB per document  */

static void attachment_free(gpointer p)
{
    Attachment *a = p;

    g_free(a->name);
    g_free(a->data);
    g_free(a->kind);
    g_free(a);
}

/* formats all four providers take as-is; others are re-encoded */
static gboolean mime_passthrough(const char *mime)
{
    return !g_strcmp0(mime, "image/png")  || !g_strcmp0(mime, "image/jpeg") ||
           !g_strcmp0(mime, "image/gif")  || !g_strcmp0(mime, "image/webp");
}

/* One file -> one attachment, or several: a scanned PDF brings its pages
 * as images. Runs on the attachment thread (texture loading is
 * thread-safe; nothing else here touches GTK). NULL with *why on error. */
static GPtrArray *attachment_load(GFile *f, GCancellable *cancel,
                                  DocProgress *prog, char **why)
{
    char *name = g_file_get_basename(f), *data = NULL, *ctype, *mime, *ext;
    gsize len = 0;
    GError *err = NULL;
    Attachment *a = NULL;
    GPtrArray *out;
    DocType dt;

    if (!g_file_load_contents(f, cancel, &data, &len, NULL, &err)) {
        *why = g_strdup_printf("%s: %s", name, err->message);
        g_error_free(err);
        g_free(name);
        return NULL;
    }
    out = g_ptr_array_new_with_free_func(attachment_free);
    ctype = g_content_type_guess(name, (const guchar *)data,
                                 MIN(len, (gsize)4096), NULL);
    mime = g_content_type_get_mime_type(ctype);
    ext = file_ext(name);
    dt = doc_sniff(data, len, ext);

    if (dt != DOC_NONE) {                        /* PDF, office, EPUB, … */
        if (len > ATT_DOC_MAX) {
            *why = g_strdup_printf("%s: document larger than %u MiB",
                                   name, (unsigned)(ATT_DOC_MAX >> 20));
        } else {
            GBytes *b = g_bytes_new_take(data, len);
            GPtrArray *pngs = g_ptr_array_new_with_free_func(
                                  (GDestroyNotify)g_bytes_unref);
            char *kind = NULL, *w = NULL, *txt;
            guint k;

            data = NULL;                         /* b owns it now */
            txt = doc_extract(ext, dt, b, cancel, prog, pngs, &kind, &w);
            if (txt) {
                a = g_new0(Attachment, 1);
                a->data = txt;
                a->kind = g_strdup(kind);
            }
            for (k = 0; k < pngs->len; k++) {    /* pages of a scan */
                Attachment *pa = g_new0(Attachment, 1);
                gsize pn = 0;
                gconstpointer pd = g_bytes_get_data(g_ptr_array_index(pngs, k), &pn);

                pa->image = TRUE;
                pa->data = g_base64_encode(pd, pn);
                pa->bytes = pn;
                pa->name = g_strdup_printf("%s · page %u", name, k + 1);
                pa->kind = g_strdup("scanned page");
                g_ptr_array_add(out, pa);
            }
            if (!txt && !pngs->len)
                *why = g_strdup_printf("%s: %s", name, w ? w : "no text found");
            g_free(kind);
            g_free(w);
            g_ptr_array_unref(pngs);
            g_bytes_unref(b);
        }
    } else if (mime && g_str_has_prefix(mime, "image/") &&
        strcmp(mime, "image/svg+xml") != 0) {
        if (len > ATT_IMG_MAX) {
            *why = g_strdup_printf("%s: image larger than %u MiB",
                                   name, (unsigned)(ATT_IMG_MAX >> 20));
        } else if (mime_passthrough(mime)) {
            a = g_new0(Attachment, 1);
            a->data = g_base64_encode((const guchar *)data, len);
        } else {                                 /* BMP, TIFF, ... -> PNG */
            GBytes *in = g_bytes_new(data, len);
            GdkTexture *t = gdk_texture_new_from_bytes(in, &err);

            g_bytes_unref(in);
            if (t) {
                GBytes *png = gdk_texture_save_to_png_bytes(t);
                gsize n = 0;
                gconstpointer d = g_bytes_get_data(png, &n);

                a = g_new0(Attachment, 1);
                a->data = g_base64_encode(d, n);
                g_bytes_unref(png);
                g_object_unref(t);
            } else {
                *why = g_strdup_printf("%s: unsupported image (%s)",
                                       name, err->message);
                g_error_free(err);
            }
        }
        if (a)
            a->image = TRUE;
    } else if (len > ATT_TXT_MAX) {
        *why = g_strdup_printf("%s: text file larger than %u MiB",
                               name, (unsigned)(ATT_TXT_MAX >> 20));
    } else if (memchr(data, '\0', len)) {
        *why = g_strdup_printf("%s: binary file (neither an image nor text)",
                               name);
    } else if (!g_utf8_validate(data, (gssize)len, NULL)) {
        /* Large logs / legacy encodings: sanitize invalid byte sequences
         * to U+FFFD instead of rejecting the file. */
        a = g_new0(Attachment, 1);
        a->data = g_utf8_make_valid(data, (gssize)len);
    } else {
        a = g_new0(Attachment, 1);
        a->data = data;                          /* takes ownership */
        data = NULL;
    }
    if (a) {
        a->name = name;
        a->bytes = len;
        name = NULL;
        g_ptr_array_insert(out, 0, a);           /* the text before its pages */
    }
    g_free(name);
    g_free(data);
    g_free(ctype);
    g_free(mime);
    g_free(ext);
    if (!out->len) {
        g_ptr_array_unref(out);
        return NULL;
    }
    return out;
}

static void att_refresh(App *app)
{
    GString *s = g_string_new(NULL);
    guint i;

    for (i = 0; i < app->att->len; i++) {
        Attachment *a = g_ptr_array_index(app->att, i);
        char *sz = g_format_size(a->bytes);
        const char *kind = a->kind ? a->kind : a->image ? "image" : NULL;

        g_string_append_printf(s, "%s%s (%s%s%s)", i ? " · " : "📎 ",
                               a->name, kind ? kind : "", kind ? ", " : "", sz);
        g_free(sz);
    }
    gtk_label_set_text(GTK_LABEL(app->att_label),
                       s->len ? s->str : "no attachments");
    gtk_widget_set_tooltip_text(app->att_label, s->len ? s->str : NULL);
    gtk_widget_set_sensitive(app->att_clear_btn,    /* also stops a read */
                             app->att->len > 0 || app->attach_job != NULL);
    g_string_free(s, TRUE);
}

/* the user turn as the model sees it: inlined text files first, the typed
 * text after them, images as separate base64 parts. The question comes
 * last so that it is the part that survives if a server cuts a prompt
 * that is too long from the front (Ollama does), and models answer long
 * documents better with the question after them. With `take` the image
 * data moves into the message (the attachments are about to be dropped
 * anyway); without it, it is copied. */
static Msg *compose_user_msg(GPtrArray *att, const char *input, gboolean take)
{
    GString *t = g_string_new(NULL);
    Msg *m;
    guint i;

    for (i = 0; i < att->len; i++) {
        Attachment *a = g_ptr_array_index(att, i);
        gsize n;

        if (a->image)
            continue;
        n = strlen(a->data);
        g_string_append_printf(t, "<file name=\"%s\">\n", a->name);
        g_string_append_len(t, a->data, (gssize)n);
        g_string_append(t, (n && a->data[n - 1] == '\n') ? "</file>\n\n"
                                                         : "\n</file>\n\n");
    }
    if (input && *input)
        g_string_append(t, input);
    else
        while (t->len && t->str[t->len - 1] == '\n')
            g_string_truncate(t, t->len - 1);
    m = msg_new("user", t->str);
    g_string_free(t, TRUE);
    for (i = 0; i < att->len; i++) {
        Attachment *a = g_ptr_array_index(att, i);

        if (!a->image)
            continue;
        if (!m->images)
            m->images = g_ptr_array_new_with_free_func(g_free);
        if (take) {
            g_ptr_array_add(m->images, a->data);
            a->data = NULL;
        } else {
            g_ptr_array_add(m->images, g_strdup(a->data));
        }
    }
    return m;
}

/* deep copy for the request preview, base64 shortened to a stub that
 * keeps the magic bytes image_mime() looks at */
static Msg *preview_copy(const Msg *src)
{
    Msg *m = msg_new(src->role, src->text);
    guint k;

    m->tool_calls = g_strdup(src->tool_calls);
    m->tool_name = g_strdup(src->tool_name);

    if (src->images && src->images->len) {
        m->images = g_ptr_array_new_with_free_func(g_free);
        for (k = 0; k < src->images->len; k++) {
            const char *b64 = g_ptr_array_index(src->images, k);
            char *sz = g_format_size(strlen(b64));

            g_ptr_array_add(m->images,
                            g_strdup_printf("%.12s…[%s base64]", b64, sz));
            g_free(sz);
        }
    }
    return m;
}

/* ================================================================== */
/*  fenced code blocks                                                */
/* ================================================================== */

typedef struct {
    char *lang;          /* lower-case info word, may be NULL */
    char *name;          /* file name: info string or "Save code", may be NULL */
    char *code;
    gboolean skip;       /* unticked in the "Save code" name dialog */
} CodeBlock;

static void code_block_free(gpointer p)
{
    CodeBlock *b = p;

    g_free(b->lang);
    g_free(b->name);
    g_free(b->code);
    g_free(b);
}

static const struct { const char *lang, *ext; } LANG_EXT[] = {
    { "python", "py" },   { "py", "py" },        { "c", "c" },
    { "h", "h" },         { "cpp", "cpp" },      { "c++", "cpp" },
    { "cxx", "cpp" },     { "cc", "cpp" },       { "hpp", "hpp" },
    { "julia", "jl" },    { "jl", "jl" },        { "bash", "sh" },
    { "sh", "sh" },       { "shell", "sh" },     { "zsh", "sh" },
    { "console", "sh" },  { "javascript", "js" },{ "js", "js" },
    { "typescript", "ts" },{ "ts", "ts" },       { "json", "json" },
    { "html", "html" },   { "css", "css" },      { "rust", "rs" },
    { "rs", "rs" },       { "go", "go" },        { "java", "java" },
    { "kotlin", "kt" },   { "kt", "kt" },        { "r", "R" },
    { "matlab", "m" },    { "octave", "m" },     { "sql", "sql" },
    { "yaml", "yaml" },   { "yml", "yaml" },     { "toml", "toml" },
    { "xml", "xml" },     { "cmake", "cmake" },  { "markdown", "md" },
    { "md", "md" },       { "latex", "tex" },    { "tex", "tex" },
    { "ini", "ini" },     { "swift", "swift" },  { "ruby", "rb" },
    { "rb", "rb" },       { "perl", "pl" },      { "lua", "lua" },
    { "fortran", "f90" }, { "glsl", "glsl" },    { "diff", "diff" },
    { "patch", "patch" }, { "csv", "csv" },      { "powershell", "ps1" },
    { "ps1", "ps1" },
};

/* basename only, harmless characters only; NULL if nothing usable */
static char *safe_name(const char *s)
{
    char *b = g_path_get_basename(s), *p;

    for (p = b; *p; p++)
        if (!g_ascii_isalnum(*p) && !strchr("._-+", *p))
            *p = '_';
    if (!*b || !strcmp(b, ".") || !strcmp(b, "..")) {
        g_free(b);
        return NULL;
    }
    return b;
}

static gboolean is_name_key(const char *k)
{
    return !g_ascii_strcasecmp(k, "title") || !g_ascii_strcasecmp(k, "file") ||
           !g_ascii_strcasecmp(k, "filename") || !g_ascii_strcasecmp(k, "name");
}

/* ```python | ```{.python} | ```python:src/main.py | ```c title="x.c"
 * | ```main.c */
static void parse_info(const char *info, char **lang, char **name)
{
    char *s = g_strstrip(g_strdup(info));
    char **tok = g_strsplit_set(s, " \t", -1);
    guint i;

    *lang = NULL;
    *name = NULL;
    for (i = 0; tok[i]; i++) {
        char *t = tok[i], *eq = strchr(t, '=');
        gsize n;

        if (!*t)
            continue;
        if (eq) {
            char *v = eq + 1;

            *eq = '\0';
            if (*name || !is_name_key(t))
                continue;
            if (*v == '"' || *v == '\'')
                v++;
            n = strlen(v);
            if (n && (v[n - 1] == '"' || v[n - 1] == '\''))
                v[n - 1] = '\0';
            *name = safe_name(v);
        } else if (!*lang) {
            char *colon;

            while (*t == '{' || *t == '.')
                t++;
            n = strlen(t);
            if (n && t[n - 1] == '}')
                t[n - 1] = '\0';
            colon = strchr(t, ':');
            if (colon) {
                *colon = '\0';
                if (!*name && colon[1])
                    *name = safe_name(colon + 1);
            }
            if (*t)
                *lang = g_ascii_strdown(t, -1);
        }
    }
    if (*lang && strchr(*lang, '.') && !*name) {   /* ```main.c */
        char *ext = g_strdup(strrchr(*lang, '.') + 1);

        *name = safe_name(*lang);
        g_free(*lang);
        *lang = ext;
    }
    g_strfreev(tok);
    g_free(s);
}

/* CommonMark-style fences: 3+ backticks or tildes, indented <= 3 spaces,
 * closed by a run of the same character at least as long. An unclosed
 * block (reply stopped mid-stream) is kept. */
static GPtrArray *extract_code(const char *md)
{
    GPtrArray *out = g_ptr_array_new_with_free_func(code_block_free);
    const char *p = md ? md : "";
    GString *body = NULL;
    char fch = 0, *lang = NULL, *name = NULL;
    gsize flen = 0;

    while (*p) {
        const char *eol = strchr(p, '\n');
        gsize llen = eol ? (gsize)(eol - p) : strlen(p);
        gsize i = 0, run = 0;
        char c;

        while (i < 3 && i < llen && p[i] == ' ')
            i++;
        c = (i < llen) ? p[i] : '\0';
        if (c == '`' || c == '~')
            while (i + run < llen && p[i + run] == c)
                run++;

        if (!body) {
            if (run >= 3) {
                char *info = g_strndup(p + i + run, llen - i - run);

                if (!(c == '`' && strchr(info, '`'))) {   /* not inline */
                    parse_info(info, &lang, &name);
                    fch = c;
                    flen = run;
                    body = g_string_new(NULL);
                }
                g_free(info);
            }
        } else {
            gsize j = i + run;

            while (j < llen && (p[j] == ' ' || p[j] == '\t' || p[j] == '\r'))
                j++;
            if (c == fch && run >= flen && j == llen) {   /* closing fence */
                CodeBlock *b = g_new0(CodeBlock, 1);

                b->lang = lang;
                b->name = name;
                b->code = g_string_free(body, FALSE);
                lang = name = NULL;
                body = NULL;
                if (*b->code)
                    g_ptr_array_add(out, b);
                else
                    code_block_free(b);
            } else {
                g_string_append_len(body, p, (gssize)llen);
                g_string_append_c(body, '\n');
            }
        }
        if (!eol)
            break;
        p = eol + 1;
    }
    if (body && body->len) {
        CodeBlock *b = g_new0(CodeBlock, 1);

        b->lang = lang;
        b->name = name;
        b->code = g_string_free(body, FALSE);
        g_ptr_array_add(out, b);
    } else {
        if (body)
            g_string_free(body, TRUE);
        g_free(lang);
        g_free(name);
    }
    return out;
}

static char *code_file_name(const CodeBlock *b, guint idx, guint total)
{
    const char *ext = "txt";
    guint i;

    if (b->name)
        return g_strdup(b->name);
    if (b->lang) {
        if (!strcmp(b->lang, "make") || !strcmp(b->lang, "makefile"))
            return g_strdup("Makefile");
        if (!strcmp(b->lang, "dockerfile"))
            return g_strdup("Dockerfile");
        for (i = 0; i < G_N_ELEMENTS(LANG_EXT); i++)
            if (!strcmp(LANG_EXT[i].lang, b->lang)) {
                ext = LANG_EXT[i].ext;
                break;
            }
    }
    return total > 1 ? g_strdup_printf("snippet-%02u.%s", idx + 1, ext)
                     : g_strdup_printf("snippet.%s", ext);
}

/* code blocks of the most recent assistant reply that has any */
static GPtrArray *last_code_blocks(App *app)
{
    guint i = app->history->len;

    while (i-- > 0) {
        Msg *m = g_ptr_array_index(app->history, i);
        GPtrArray *b;

        if (g_strcmp0(m->role, "assistant"))
            continue;
        b = extract_code(m->text);
        if (b->len)
            return b;
        g_ptr_array_unref(b);
    }
    return NULL;
}

/* ================================================================== */
/*  file dialogs: attach, save chat, save code                        */
/* ================================================================== */

/* ------------------------------------------------------------------ */
/*  names for saved chats and code files                              */
/* ------------------------------------------------------------------ */

/* A file name from what was typed: path separators and control
 * characters become '_', anything else (spaces, æøå, …) is kept.
 * NULL if nothing usable is left. */
static char *file_name_clean(const char *s)
{
    char *b = g_strstrip(g_strdup(s ? s : "")), *p;
    gsize n;

    for (p = b; *p; p++)
        if (*p == '/' || *p == '\\' || (guchar)*p < 0x20 || *p == 0x7f)
            *p = '_';
    n = strlen(b);
    while (n && (b[n - 1] == '.' || b[n - 1] == ' '))
        b[--n] = '\0';
    if (!*b) {
        g_free(b);
        return NULL;
    }
    return b;
}

static char *chat_date_name(void)
{
    GDateTime *now = g_date_time_new_now_local();
    char *s = g_date_time_format(now, "chat-%Y%m%d-%H%M");

    g_date_time_unref(now);
    return s;
}

/* the opening words of the first prompt, else chat-<date> */
static char *chat_suggest_name(App *app)
{
    guint i;

    for (i = 0; i < app->history->len; i++) {
        Msg *m = g_ptr_array_index(app->history, i);
        const char *t = m->text ? m->text : "", *eol;
        char *line, *cut, *sp, *clean;

        if (g_strcmp0(m->role, "user"))
            continue;
        while (g_ascii_isspace(*t))
            t++;
        while (g_str_has_prefix(t, "<file name=")) {   /* attachments first */
            const char *e = strstr(t, "</file>");

            if (!e)
                break;
            t = e + strlen("</file>");
            while (g_ascii_isspace(*t))
                t++;
        }
        if (!*t || g_str_has_prefix(t, "<file name="))
            break;
        eol = strpbrk(t, "\r\n");
        line = eol ? g_strndup(t, (gsize)(eol - t)) : g_strdup(t);
        cut = g_utf8_substring(line, 0, MIN(g_utf8_strlen(line, -1), 48));
        if (strlen(cut) < strlen(line) && (sp = strrchr(cut, ' ')) != NULL &&
            sp - cut > 16)
            *sp = '\0';                    /* do not stop inside a word */
        clean = file_name_clean(cut);
        g_free(cut);
        g_free(line);
        if (clean)
            return clean;
        break;
    }
    return chat_date_name();
}

/* the chat's name also titles the window */
static void chat_set_name(App *app, const char *name)
{
    if (name != app->chat_name) {
        g_free(app->chat_name);
        app->chat_name = (name && *name) ? g_strdup(name) : NULL;
    }
    if (app->closing)
        return;
    tab_refresh(app);                      /* the tab and the window title */
}

/* the modal name window shown by "Save chat…" and "Save code…" */
typedef struct {
    App       *app;
    GtkWindow *win;
    GtkWidget *name_e, *fmt_dd;   /* chat: name and format */
    GPtrArray *blocks;            /* code: CodeBlock*, a reference */
    GPtrArray *entries, *checks;  /* code: per-block widgets, borrowed;
                                   * a check is NULL for a single block */
} NameDlg;

static void name_dlg_free(NameDlg *d)
{
    if (d->blocks)
        g_ptr_array_unref(d->blocks);
    if (d->entries)
        g_ptr_array_unref(d->entries);
    if (d->checks)
        g_ptr_array_unref(d->checks);
    g_free(d);
}

static gboolean on_name_dlg_key(GtkEventControllerKey *c, guint keyval,
                                guint keycode, GdkModifierType state,
                                gpointer win)
{
    (void)c;
    (void)keycode;
    (void)state;
    if (keyval != GDK_KEY_Escape)
        return FALSE;
    gtk_window_close(GTK_WINDOW(win));
    return TRUE;
}

static GtkWidget *hint_label(const char *text)
{
    GtkWidget *l = gtk_label_new(text);

    gtk_label_set_wrap(GTK_LABEL(l), TRUE);
    gtk_label_set_xalign(GTK_LABEL(l), 0.0f);
    gtk_widget_add_css_class(l, "name-hint");
    gtk_widget_add_css_class(l, "dim-label");
    return l;
}

/* Window with an empty content box above a Cancel / <ok> row. Enter in
 * an entry presses <ok>, Escape cancels. `d` is freed with the window. */
static NameDlg *name_dlg_new(App *app, const char *title, const char *ok_label,
                             GCallback on_ok, GtkWidget **content)
{
    NameDlg *d = g_new0(NameDlg, 1);
    GtkWidget *win = gtk_window_new();
    GtkWidget *outer = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    GtkWidget *row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    GtkWidget *cancel = gtk_button_new_with_label("Cancel");
    GtkWidget *ok = gtk_button_new_with_label(ok_label);
    GtkEventController *key = gtk_event_controller_key_new();

    d->app = app;
    d->win = GTK_WINDOW(win);
    gtk_window_set_title(d->win, title);
    gtk_window_set_transient_for(d->win, app->win);
    gtk_window_set_modal(d->win, TRUE);
    gtk_window_set_destroy_with_parent(d->win, TRUE);
    gtk_window_set_default_size(d->win, 480, -1);
    margins(outer, 12);
    *content = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_widget_set_vexpand(*content, TRUE);
    gtk_box_append(GTK_BOX(outer), *content);
    gtk_widget_set_halign(row, GTK_ALIGN_END);
    gtk_widget_add_css_class(ok, "suggested-action");
    gtk_box_append(GTK_BOX(row), cancel);
    gtk_box_append(GTK_BOX(row), ok);
    gtk_box_append(GTK_BOX(outer), row);
    gtk_window_set_child(d->win, outer);
    gtk_window_set_default_widget(d->win, ok);
    g_signal_connect_swapped(cancel, "clicked",
                             G_CALLBACK(gtk_window_close), win);
    g_signal_connect(ok, "clicked", on_ok, d);
    g_signal_connect(key, "key-pressed", G_CALLBACK(on_name_dlg_key), win);
    gtk_widget_add_controller(win, key);
    g_signal_connect_swapped(win, "destroy", G_CALLBACK(name_dlg_free), d);
    return d;
}

/* open the file dialog where the last file of this kind went */
static void dialog_set_folder(GtkFileDialog *fd, const char *dir)
{
    GFile *f;

    if (!dir || !*dir)
        return;
    f = g_file_new_for_path(dir);
    gtk_file_dialog_set_initial_folder(fd, f);
    g_object_unref(f);
}

static void remember_dir(App *app, char **slot, GFile *dir)
{
    char *p = dir ? g_file_get_path(dir) : NULL;

    if (p && g_strcmp0(p, *slot)) {
        g_free(*slot);
        *slot = p;
        config_save_later(app);
    } else {
        g_free(p);
    }
}

/* TRUE when the dialog produced nothing; silent if the user cancelled */
static gboolean dialog_aborted(App *app, GError *err)
{
    if (!err)
        return app->closing;
    if (!app->closing &&
        !g_error_matches(err, GTK_DIALOG_ERROR, GTK_DIALOG_ERROR_DISMISSED) &&
        !g_error_matches(err, GTK_DIALOG_ERROR, GTK_DIALOG_ERROR_CANCELLED))
        show_error(app, err->message);
    g_error_free(err);
    return TRUE;
}

static gboolean write_text(GFile *f, const char *data, char **why)
{
    GError *err = NULL;

    if (g_file_replace_contents(f, data, strlen(data), NULL, FALSE,
                                G_FILE_CREATE_NONE, NULL, NULL, &err))
        return TRUE;
    *why = g_strdup(err->message);
    g_error_free(err);
    return FALSE;
}

static void attach_job_free(AttachJob *j)
{
    if (j->tick_id)
        g_source_remove(j->tick_id);
    g_ptr_array_unref(j->files);
    g_ptr_array_unref(j->loaded);
    g_string_free(j->bad, TRUE);
    g_object_unref(j->cancel);
    g_free(j);
}

static gboolean attach_done_idle(gpointer data)
{
    AttachJob *j = data;
    App *app = j->app;
    guint i;

    if (j->thread) {
        g_thread_join(j->thread);
        j->thread = NULL;
    }
    if (app->attach_job == j)
        app->attach_job = NULL;
    if (j->tick_id) {
        g_source_remove(j->tick_id);
        j->tick_id = 0;
    }
    if (!app->closing && g_cancellable_is_cancelled(j->cancel)) {
        att_refresh(app);
        gtk_widget_set_sensitive(app->attach_btn, TRUE);
        set_status(app, "reading the attachments was stopped");
    } else if (!app->closing) {
        for (i = 0; i < j->loaded->len; i++)  /* ownership moves to app->att */
            g_ptr_array_add(app->att, g_ptr_array_index(j->loaded, i));
        g_ptr_array_set_free_func(j->loaded, NULL);
        att_refresh(app);
        gtk_widget_set_sensitive(app->attach_btn, TRUE);
        set_status(app, "%u attachment%s added", j->loaded->len,
                   j->loaded->len == 1 ? "" : "s");
        if (j->bad->len)
            show_error(app, j->bad->str);
    }
    attach_job_free(j);
    return G_SOURCE_REMOVE;
}

/* reads and converts the files; a big PDF or LibreOffice can take seconds */
static gpointer attach_thread(gpointer data)
{
    AttachJob *j = data;
    guint i, k;

    for (i = 0; i < j->files->len; i++) {
        GPtrArray *got;
        char *why = NULL;

        if (g_cancellable_is_cancelled(j->cancel))
            break;
        g_atomic_int_set(&j->prog.done, 0);
        g_atomic_int_set(&j->prog.total, 0);
        g_atomic_int_set(&j->file_no, (gint)i + 1);
        got = attachment_load(g_ptr_array_index(j->files, i), j->cancel,
                              &j->prog, &why);
        if (got) {
            for (k = 0; k < got->len; k++)
                g_ptr_array_add(j->loaded, g_ptr_array_index(got, k));
            g_ptr_array_set_free_func(got, NULL);
            g_ptr_array_unref(got);
        } else {
            g_string_append_printf(j->bad, "%s\n", why ? why : "unreadable file");
        }
        g_free(why);
    }
    g_idle_add(attach_done_idle, j);
    return NULL;
}

/* "reading file 1 of 2: page 37 of 120…" while OCR or a big PDF runs */
static gboolean attach_tick(gpointer data)
{
    AttachJob *j = data;
    App *app = j->app;
    int f = g_atomic_int_get(&j->file_no);
    int d = g_atomic_int_get(&j->prog.done), t = g_atomic_int_get(&j->prog.total);

    if (app->closing) {
        j->tick_id = 0;
        return G_SOURCE_REMOVE;
    }
    if (t > 0)
        set_status(app, "reading file %d of %u: page %d of %d… (Clear stops)",
                   f, j->files->len, d, t);
    else
        set_status(app, "reading file %d of %u… (Clear stops)", f, j->files->len);
    return G_SOURCE_CONTINUE;
}

static void attach_done(GObject *src, GAsyncResult *res, gpointer data)
{
    App *app = data;
    GError *err = NULL;
    GListModel *files = gtk_file_dialog_open_multiple_finish(
                            GTK_FILE_DIALOG(src), res, &err);
    AttachJob *j;
    guint i, n;

    if (dialog_aborted(app, err) || !files || app->attach_job) {
        if (files)
            g_object_unref(files);
        return;
    }
    j = g_new0(AttachJob, 1);
    j->app = app;
    j->files = g_ptr_array_new_with_free_func(g_object_unref);
    j->loaded = g_ptr_array_new_with_free_func(attachment_free);
    j->bad = g_string_new(NULL);
    j->cancel = g_cancellable_new();
    n = g_list_model_get_n_items(files);
    for (i = 0; i < n; i++)
        g_ptr_array_add(j->files, g_list_model_get_item(files, i));
    g_object_unref(files);
    app->attach_job = j;
    gtk_widget_set_sensitive(app->attach_btn, FALSE);
    set_status(app, "reading %u file%s…", n, n == 1 ? "" : "s");
    j->tick_id = g_timeout_add(400, attach_tick, j);
    gtk_widget_set_sensitive(app->att_clear_btn, TRUE);
    j->thread = g_thread_new("attach", attach_thread, j);
}

static void add_filter(GListStore *s, const char *label,
                       const char *mime, const char *pattern)
{
    GtkFileFilter *f = gtk_file_filter_new();

    gtk_file_filter_set_name(f, label);
    if (mime)
        gtk_file_filter_add_mime_type(f, mime);
    if (pattern)
        gtk_file_filter_add_pattern(f, pattern);
    g_list_store_append(s, f);
    g_object_unref(f);
}

/* every extension DOC_EXTS lists, upper case too */
static void add_doc_filter(GListStore *s)
{
    GtkFileFilter *f = gtk_file_filter_new();
    char **ext = g_strsplit(DOC_EXTS, " ", -1);
    guint i;

    gtk_file_filter_set_name(f, "Documents (PDF, Word, OpenDocument, …)");
    for (i = 0; ext[i]; i++)
        if (*ext[i]) {
            char *lo = g_strdup_printf("*.%s", ext[i]);
            char *up = g_ascii_strup(lo, -1);

            gtk_file_filter_add_pattern(f, lo);
            gtk_file_filter_add_pattern(f, up);
            g_free(lo);
            g_free(up);
        }
    g_strfreev(ext);
    g_list_store_append(s, f);
    g_object_unref(f);
}

static void on_attach(GtkButton *b, gpointer data)
{
    App *app = data;
    GtkFileDialog *d;
    GListStore *flt;

    (void)b;
    if (app->attach_job)                   /* the button is insensitive anyway */
        return;
    if (!file_dialog_ok(app))
        return;
    d = gtk_file_dialog_new();
    flt = g_list_store_new(GTK_TYPE_FILE_FILTER);
    add_filter(flt, "All files", NULL, "*");
    add_doc_filter(flt);
    add_filter(flt, "Images", "image/*", NULL);
    add_filter(flt, "Text", "text/*", NULL);
    gtk_file_dialog_set_title(d, "Attach images, documents or text files");
    gtk_file_dialog_set_filters(d, G_LIST_MODEL(flt));
    g_object_unref(flt);
    gtk_file_dialog_open_multiple(d, app->win, NULL, attach_done, app);
    g_object_unref(d);                     /* the async task holds a ref */
}

static void on_att_clear(GtkButton *b, gpointer data)
{
    App *app = data;

    (void)b;
    if (app->attach_job) {                 /* a long OCR run, say */
        g_cancellable_cancel(app->attach_job->cancel);
        set_status(app, "stopping…");
    }
    g_ptr_array_set_size(app->att, 0);
    att_refresh(app);
}

static char *chat_markdown(App *app)
{
    GString *s = g_string_new(NULL);
    GDateTime *now = g_date_time_new_now_local();
    char *ts = g_date_time_format(now, "%Y-%m-%d %H:%M");
    guint i;

    g_string_append_printf(s, "# %s\n\n*%s · %s · %s*\n",
        app->chat_name ? app->chat_name : "Chat transcript",
        prov_get(app->prov_id)->label, current_model(app), ts);
    for (i = 0; i < app->history->len; i++) {
        Msg *m = g_ptr_array_index(app->history, i);
        const char *who = !g_strcmp0(m->role, "system")    ? "System"
                        : !g_strcmp0(m->role, "tool")      ? "Web search"
                        : !g_strcmp0(m->role, "assistant") ? "Assistant"
                                                           : "User";

        g_string_append_printf(s, "\n## %s\n\n%s\n", who, m->text ? m->text : "");
        if (m->images && m->images->len)
            g_string_append_printf(s, "\n*(%u image%s attached)*\n",
                                   m->images->len,
                                   m->images->len == 1 ? "" : "s");
    }
    g_free(ts);
    g_date_time_unref(now);
    return g_string_free(s, FALSE);
}

/* canonical history, images included: a faithful archive */
static char *chat_json(App *app)
{
    JsonObject *root = json_object_new();
    JsonNode *node = json_node_new(JSON_NODE_OBJECT);
    GDateTime *now = g_date_time_new_now_local();
    char *ts = g_date_time_format_iso8601(now), *out;

    if (app->chat_name)
        json_object_set_string_member(root, "title", app->chat_name);
    json_object_set_string_member(root, "provider",
                                  prov_get(app->prov_id)->id_name);
    json_object_set_string_member(root, "model", current_model(app));
    json_object_set_string_member(root, "saved", ts);
    json_object_set_array_member(root, "messages",
                                 ollama_messages(app->history, TRUE));
    json_node_take_object(node, root);
    out = node_to_string(node, TRUE);
    json_node_unref(node);
    g_free(ts);
    g_date_time_unref(now);
    return out;
}

static void save_chat_done(GObject *src, GAsyncResult *res, gpointer data)
{
    App *app = data;
    GError *err = NULL;
    GFile *f = gtk_file_dialog_save_finish(GTK_FILE_DIALOG(src), res, &err);
    char *base, *lower, *body, *why = NULL;

    if (dialog_aborted(app, err) || !f) {
        if (f)
            g_object_unref(f);
        return;
    }
    base = g_file_get_basename(f);
    lower = g_ascii_strdown(base, -1);
    body = g_str_has_suffix(lower, ".json") ? chat_json(app)
                                            : chat_markdown(app);
    if (write_text(f, body, &why)) {
        GFile *dir = g_file_get_parent(f);

        remember_dir(app, &app->chat_dir, dir);
        if (dir)
            g_object_unref(dir);
        set_status(app, "chat saved: %s", base);
    } else {
        show_error(app, why);
        g_free(why);
    }
    g_free(body);
    g_free(lower);
    g_free(base);
    g_object_unref(f);
}

/* name dialog confirmed: on to the file dialog, name filled in */
static void on_chat_name_ok(GtkButton *b, gpointer data)
{
    NameDlg *d = data;
    App *app = d->app;
    char *name = file_name_clean(
                     gtk_editable_get_text(GTK_EDITABLE(d->name_e)));
    char *lower, *fname;
    GtkFileDialog *fd;
    gsize n;

    (void)b;
    app->chat_fmt =
        gtk_drop_down_get_selected(GTK_DROP_DOWN(d->fmt_dd)) == 1 ? 1 : 0;
    if (!name)
        name = chat_date_name();
    /* a typed extension picks the format and is not part of the title */
    lower = g_ascii_strdown(name, -1);
    n = strlen(name);
    if (n > 5 && g_str_has_suffix(lower, ".json")) {
        app->chat_fmt = 1;
        name[n - 5] = '\0';
    } else if (n > 3 && g_str_has_suffix(lower, ".md")) {
        app->chat_fmt = 0;
        name[n - 3] = '\0';
    }
    g_free(lower);
    chat_set_name(app, name);
    fname = g_strconcat(name, app->chat_fmt ? ".json" : ".md", NULL);

    fd = gtk_file_dialog_new();
    gtk_file_dialog_set_title(fd, "Save chat");
    gtk_file_dialog_set_initial_name(fd, fname);
    dialog_set_folder(fd, app->chat_dir);
    gtk_file_dialog_save(fd, app->win, NULL, save_chat_done, app);
    g_object_unref(fd);
    g_free(fname);
    g_free(name);
    gtk_window_destroy(d->win);            /* frees d */
}

/* "Save chat…": ask for the chat's name and format first */
static void on_save_chat(GtkButton *b, gpointer data)
{
    static const char *const fmts[] = {
        "Markdown (.md)", "JSON, full history with images (.json)", NULL
    };
    App *app = data;
    NameDlg *d;
    GtkWidget *box, *grid, *w;
    char *name;
    guint i, turns = 0;

    (void)b;
    if (!file_dialog_ok(app))
        return;
    sync_system(app);
    for (i = 0; i < app->history->len; i++)
        if (g_strcmp0(((Msg *)g_ptr_array_index(app->history, i))->role,
                      "system"))
            turns++;
    if (!turns) {
        set_status(app, "nothing to save yet");
        return;
    }
    d = name_dlg_new(app, "Save chat", "Choose location…",
                     G_CALLBACK(on_chat_name_ok), &box);
    grid = gtk_grid_new();
    gtk_grid_set_row_spacing(GTK_GRID(grid), 6);
    gtk_grid_set_column_spacing(GTK_GRID(grid), 8);

    w = gtk_label_new("Name");
    gtk_widget_set_halign(w, GTK_ALIGN_START);
    gtk_grid_attach(GTK_GRID(grid), w, 0, 0, 1, 1);
    d->name_e = gtk_entry_new();
    gtk_widget_set_hexpand(d->name_e, TRUE);
    gtk_entry_set_activates_default(GTK_ENTRY(d->name_e), TRUE);
    gtk_grid_attach(GTK_GRID(grid), d->name_e, 1, 0, 1, 1);

    w = gtk_label_new("Format");
    gtk_widget_set_halign(w, GTK_ALIGN_START);
    gtk_grid_attach(GTK_GRID(grid), w, 0, 1, 1, 1);
    d->fmt_dd = gtk_drop_down_new_from_strings(fmts);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(d->fmt_dd), app->chat_fmt);
    gtk_grid_attach(GTK_GRID(grid), d->fmt_dd, 1, 1, 1, 1);

    gtk_box_append(GTK_BOX(box), grid);
    gtk_box_append(GTK_BOX(box), hint_label(
        "The name becomes the file name, the title inside the file and "
        "the window title."));

    name = app->chat_name ? g_strdup(app->chat_name) : chat_suggest_name(app);
    gtk_editable_set_text(GTK_EDITABLE(d->name_e), name);
    g_free(name);
    gtk_window_present(d->win);
    gtk_widget_grab_focus(d->name_e);
}

typedef struct {
    App       *app;
    GPtrArray *blocks;    /* CodeBlock* */
} CodeJob;

static void code_job_free(CodeJob *j)
{
    g_ptr_array_unref(j->blocks);
    g_free(j);
}

/* scripts with a shebang are made executable */
static gboolean write_code(GFile *f, const CodeBlock *b, char **why)
{
    char *path;

    if (!write_text(f, b->code, why))
        return FALSE;
    if (g_str_has_prefix(b->code, "#!") && (path = g_file_get_path(f))) {
        g_chmod(path, 0755);
        g_free(path);
    }
    return TRUE;
}

/* name.ext, name-2.ext, name-3.ext, ... : never overwrite in folder mode */
static GFile *unique_child(GFile *dir, const char *name)
{
    GFile *f = g_file_get_child(dir, name);
    const char *dot = strrchr(name, '.');
    int stem = (dot && dot != name) ? (int)(dot - name) : (int)strlen(name);
    guint k;

    for (k = 2; k < 1000 && g_file_query_exists(f, NULL); k++) {
        char *alt = g_strdup_printf("%.*s-%u%s", stem, name, k, name + stem);

        g_object_unref(f);
        f = g_file_get_child(dir, alt);
        g_free(alt);
    }
    return f;
}

static void save_code_file_done(GObject *src, GAsyncResult *res, gpointer data)
{
    CodeJob *job = data;
    App *app = job->app;
    GError *err = NULL;
    GFile *f = gtk_file_dialog_save_finish(GTK_FILE_DIALOG(src), res, &err);
    char *why = NULL, *base;
    guint i;

    if (dialog_aborted(app, err) || !f) {
        if (f)
            g_object_unref(f);
        code_job_free(job);
        return;
    }
    base = g_file_get_basename(f);
    for (i = 0; i < job->blocks->len; i++)       /* the one ticked block */
        if (!((CodeBlock *)g_ptr_array_index(job->blocks, i))->skip)
            break;
    if (i == job->blocks->len) {
        set_status(app, "no code block selected");
    } else if (write_code(f, g_ptr_array_index(job->blocks, i), &why)) {
        GFile *dir = g_file_get_parent(f);

        remember_dir(app, &app->code_dir, dir);
        if (dir)
            g_object_unref(dir);
        set_status(app, "code saved: %s", base);
    } else {
        show_error(app, why);
        g_free(why);
    }
    g_free(base);
    g_object_unref(f);
    code_job_free(job);
}

static void save_code_dir_done(GObject *src, GAsyncResult *res, gpointer data)
{
    CodeJob *job = data;
    App *app = job->app;
    GError *err = NULL;
    GFile *dir = gtk_file_dialog_select_folder_finish(GTK_FILE_DIALOG(src),
                                                      res, &err);
    GString *bad;
    char *dname;
    guint i, ok = 0, want = 0;

    if (dialog_aborted(app, err) || !dir) {
        if (dir)
            g_object_unref(dir);
        code_job_free(job);
        return;
    }
    bad = g_string_new(NULL);
    for (i = 0; i < job->blocks->len; i++) {
        CodeBlock *b = g_ptr_array_index(job->blocks, i);
        char *name, *why = NULL;
        GFile *f;

        if (b->skip)
            continue;
        want++;
        name = code_file_name(b, i, job->blocks->len);
        f = unique_child(dir, name);
        if (write_code(f, b, &why)) {
            ok++;
        } else {
            g_string_append_printf(bad, "%s: %s\n", name, why);
            g_free(why);
        }
        g_object_unref(f);
        g_free(name);
    }
    dname = g_file_get_basename(dir);
    if (ok)
        remember_dir(app, &app->code_dir, dir);
    set_status(app, "%u of %u code files saved in %s", ok, want, dname);
    if (bad->len)
        show_error(app, bad->str);
    g_free(dname);
    g_string_free(bad, TRUE);
    g_object_unref(dir);
    code_job_free(job);
}

/* name dialog confirmed: one ticked block goes through a save dialog,
 * several go into a folder */
static void on_code_names_ok(GtkButton *b, gpointer data)
{
    NameDlg *d = data;
    App *app = d->app;
    CodeBlock *one = NULL;
    CodeJob *job;
    GtkFileDialog *fd;
    guint i, n = 0;

    (void)b;
    for (i = 0; i < d->blocks->len; i++) {
        CodeBlock *cb = g_ptr_array_index(d->blocks, i);
        GtkWidget *chk = g_ptr_array_index(d->checks, i);
        char *name = file_name_clean(gtk_editable_get_text(
                         GTK_EDITABLE(g_ptr_array_index(d->entries, i))));

        cb->skip = chk && !gtk_check_button_get_active(GTK_CHECK_BUTTON(chk));
        if (name) {
            g_free(cb->name);
            cb->name = name;
        } else if (!cb->name) {            /* emptied: back to the default */
            cb->name = code_file_name(cb, i, d->blocks->len);
        }
        if (!cb->skip) {
            n++;
            if (!one)
                one = cb;
        }
    }
    if (!n) {                              /* keep the dialog open */
        gtk_window_set_title(d->win, "Save code — tick at least one block");
        return;
    }
    job = g_new0(CodeJob, 1);
    job->app = app;
    job->blocks = g_ptr_array_ref(d->blocks);
    fd = gtk_file_dialog_new();
    dialog_set_folder(fd, app->code_dir);
    if (n == 1) {
        gtk_file_dialog_set_title(fd, "Save code");
        gtk_file_dialog_set_initial_name(fd, one->name);
        gtk_file_dialog_save(fd, app->win, NULL, save_code_file_done, job);
    } else {
        char *title = g_strdup_printf("Folder for %u code files", n);

        gtk_file_dialog_set_title(fd, title);
        gtk_file_dialog_select_folder(fd, app->win, NULL,
                                      save_code_dir_done, job);
        g_free(title);
    }
    g_object_unref(fd);
    gtk_window_destroy(d->win);            /* frees d */
}

/* "Save code…": one editable file name per code block of the latest
 * reply that has any */
static void on_save_code(GtkButton *b, gpointer data)
{
    App *app = data;
    GPtrArray *blocks = last_code_blocks(app);
    NameDlg *d;
    GtkWidget *box, *grid, *sw;
    guint i;

    (void)b;
    if (blocks && !file_dialog_ok(app)) {
        g_ptr_array_unref(blocks);
        return;
    }
    if (!blocks) {
        set_status(app, "no code blocks in the replies");
        gtk_widget_set_sensitive(app->code_btn, FALSE);
        return;
    }
    d = name_dlg_new(app, blocks->len == 1 ? "Save code" : "Save code files",
                     blocks->len == 1 ? "Choose location…" : "Choose folder…",
                     G_CALLBACK(on_code_names_ok), &box);
    d->blocks = blocks;
    d->entries = g_ptr_array_new();
    d->checks = g_ptr_array_new();
    gtk_box_append(GTK_BOX(box), hint_label(blocks->len == 1
        ? "File name for the code block of the latest reply."
        : "File names for the code blocks of the latest reply. Untick a "
          "block to leave it out; hover a block to see how it starts."));

    grid = gtk_grid_new();
    gtk_grid_set_row_spacing(GTK_GRID(grid), 6);
    gtk_grid_set_column_spacing(GTK_GRID(grid), 8);
    for (i = 0; i < blocks->len; i++) {
        CodeBlock *cb = g_ptr_array_index(blocks, i);
        char *name = code_file_name(cb, i, blocks->len);
        char *head = g_strndup(cb->code, 400);
        char *tip = g_utf8_make_valid(head, -1);
        char *lbl;
        const char *p;
        guint lines = 0;
        GtkWidget *tag, *e = gtk_entry_new();

        for (p = cb->code; *p; p++)
            if (*p == '\n')
                lines++;
        lbl = g_strdup_printf("%u · %s · %u line%s", i + 1,
                              cb->lang ? cb->lang : "text", lines,
                              lines == 1 ? "" : "s");
        if (blocks->len == 1) {
            tag = gtk_label_new(lbl);
            gtk_widget_set_halign(tag, GTK_ALIGN_START);
            g_ptr_array_add(d->checks, NULL);
        } else {
            tag = gtk_check_button_new_with_label(lbl);
            gtk_check_button_set_active(GTK_CHECK_BUTTON(tag), TRUE);
            g_object_bind_property(tag, "active", e, "sensitive",
                                   G_BINDING_SYNC_CREATE);
            g_ptr_array_add(d->checks, tag);
        }
        gtk_widget_set_tooltip_text(tag, tip);
        gtk_editable_set_text(GTK_EDITABLE(e), name);
        gtk_widget_set_hexpand(e, TRUE);
        gtk_entry_set_activates_default(GTK_ENTRY(e), TRUE);
        gtk_grid_attach(GTK_GRID(grid), tag, 0, (int)i, 1, 1);
        gtk_grid_attach(GTK_GRID(grid), e, 1, (int)i, 1, 1);
        g_ptr_array_add(d->entries, e);
        g_free(lbl);
        g_free(tip);
        g_free(head);
        g_free(name);
    }
    sw = gtk_scrolled_window_new();
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(sw),
                                   GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    gtk_scrolled_window_set_propagate_natural_height(GTK_SCROLLED_WINDOW(sw),
                                                     TRUE);
    gtk_scrolled_window_set_max_content_height(GTK_SCROLLED_WINDOW(sw), 380);
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(sw), grid);
    gtk_box_append(GTK_BOX(box), sw);

    gtk_window_present(d->win);
    gtk_widget_grab_focus(g_ptr_array_index(d->entries, 0));
}

/* ================================================================== */
/*  web search: running the tools Ollama asked for, and the check     */
/* ================================================================== */

static void start_request(App *app, guint retries);
static void turn_finish_ui(App *app);

static size_t collect_write_cb(char *ptr, size_t s, size_t n, void *ud)
{
    g_string_append_len((GString *)ud, ptr, (gssize)(s * n));
    return s * n;
}

/* so Stop is noticed while a search is in flight */
static int post_progress(void *ud, curl_off_t dltotal, curl_off_t dlnow,
                         curl_off_t ultotal, curl_off_t ulnow)
{
    gint *cancel = ud;

    (void)dltotal;
    (void)dlnow;
    (void)ultotal;
    (void)ulnow;
    return (cancel && g_atomic_int_get(cancel)) ? 1 : 0;
}

/* blocking JSON POST on its own handle; returns the body or NULL */
static char *http_post_json(const char *url, const char *body,
                            const char *bearer, gint *cancel,
                            long *code_out, char **err)
{
    GString *out = g_string_new(NULL);
    struct curl_slist *h = NULL;
    CURL *c = curl_easy_init();
    CURLcode rc;
    long code = 0;

    if (!c) {
        *err = g_strdup("curl init failed");
        g_string_free(out, TRUE);
        return NULL;
    }
    h = curl_slist_append(h, "Content-Type: application/json");
    h = curl_slist_append(h, "Accept: application/json");
    h = curl_slist_append(h, "Expect:");
    if (bearer && *bearer) {
        char *line = g_strdup_printf("Authorization: Bearer %s", bearer);

        h = curl_slist_append(h, line);
        g_free(line);
    }
    curl_easy_setopt(c, CURLOPT_URL, url);
    curl_easy_setopt(c, CURLOPT_HTTPHEADER, h);
    curl_easy_setopt(c, CURLOPT_POSTFIELDS, body);
    curl_easy_setopt(c, CURLOPT_POSTFIELDSIZE_LARGE,
                     (curl_off_t)strlen(body));
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, collect_write_cb);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, out);
    curl_easy_setopt(c, CURLOPT_XFERINFOFUNCTION, post_progress);
    curl_easy_setopt(c, CURLOPT_XFERINFODATA, cancel);
    curl_easy_setopt(c, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 15L);
    curl_easy_setopt(c, CURLOPT_TIMEOUT, SEARCH_HTTP_TIMEOUT);
    curl_easy_setopt(c, CURLOPT_USERAGENT, "ollama-gui/1.2");
    rc = curl_easy_perform(c);
    curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
    curl_slist_free_all(h);
    curl_easy_cleanup(c);
    if (code_out)
        *code_out = code;
    if (rc != CURLE_OK) {
        *err = g_strdup_printf("%s", curl_easy_strerror(rc));
        g_string_free(out, TRUE);
        return NULL;
    }
    return g_string_free(out, FALSE);
}

/* The context a model was trained for, from /api/show: model_info has
 * "<architecture>.context_length". -1 when it cannot be found. Called
 * on the chat worker thread, before the request is built. */
static int ollama_model_ctx_max(const char *host, const char *model,
                                gint *cancel)
{
    JsonObject *o = json_object_new();
    JsonNode *n = json_node_new(JSON_NODE_OBJECT);
    JsonParser *jp;
    char *req, *base, *url, *body, *err = NULL;
    long code = 0;
    int best = -1;

    json_object_set_string_member(o, "model", model ? model : "");
    json_node_take_object(n, o);
    req = j_ser(n);
    json_node_unref(n);
    base = strip_host(host, prov_get(PROV_OLLAMA)->default_host);
    url = g_strdup_printf("%s/api/show", base);
    body = http_post_json(url, req, NULL, cancel, &code, &err);
    jp = json_parser_new();
    if (body && code < 400 && json_parser_load_from_data(jp, body, -1, NULL)) {
        JsonNode *rn = json_parser_get_root(jp);
        JsonObject *mi = (rn && JSON_NODE_HOLDS_OBJECT(rn))
                         ? j_obj(json_node_get_object(rn), "model_info") : NULL;
        GList *names = mi ? json_object_get_members(mi) : NULL, *l;

        for (l = names; l; l = l->next)
            if (g_str_has_suffix(l->data, ".context_length")) {
                gint64 v = j_int(mi, l->data, -1);

                if (v > 0 && v <= G_MAXINT)
                    best = MAX(best, (int)v);
            }
        g_list_free(names);
    }
    g_object_unref(jp);
    g_free(body);
    g_free(err);
    g_free(url);
    g_free(base);
    g_free(req);
    return best;
}

/* ---- after a dropped connection ------------------------------------ */

enum { SERVER_UNKNOWN, SERVER_UP, SERVER_BACK, SERVER_DOWN };

/* does an Ollama answer at `base` (GET /api/version, a few seconds)? */
static gboolean ollama_answers(const char *base)
{
    CURL *c = curl_easy_init();
    GString *sink = g_string_new(NULL);
    char *url = g_strdup_printf("%s/api/version", base);
    long code = 0;
    CURLcode rc = CURLE_FAILED_INIT;

    if (c) {
        curl_easy_setopt(c, CURLOPT_URL, url);
        curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, collect_write_cb);
        curl_easy_setopt(c, CURLOPT_WRITEDATA, sink);
        curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 2L);
        curl_easy_setopt(c, CURLOPT_TIMEOUT, 3L);
        rc = curl_easy_perform(c);
        curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
        curl_easy_cleanup(c);
    }
    g_string_free(sink, TRUE);
    g_free(url);
    return rc == CURLE_OK && code == 200;
}

static gboolean host_is_local(const char *base)
{
    const char *p = strstr(base, "://");

    p = p ? p + 3 : base;
    return g_str_has_prefix(p, "localhost") || g_str_has_prefix(p, "127.") ||
           g_str_has_prefix(p, "[::1]") || g_str_has_prefix(p, "0.0.0.0");
}

/* `key`'s value in a logfmt line (key=value or key="quoted \"value\""),
 * or NULL */
static char *logfmt_value(const char *line, const char *key)
{
    gsize kl = strlen(key);
    const char *p = line;
    GString *v;

    while ((p = strstr(p, key)) != NULL) {
        if ((p == line || p[-1] == ' ') && p[kl] == '=')
            break;
        p += kl;
    }
    if (!p)
        return NULL;
    p += kl + 1;
    v = g_string_new(NULL);
    if (*p == '"') {
        for (p++; *p && *p != '"'; p++) {
            if (*p == '\\' && p[1])
                p++;
            g_string_append_c(v, *p);
        }
    } else {
        while (*p && *p != ' ')
            g_string_append_c(v, *p++);
    }
    return g_string_free(v, FALSE);
}

/* an Ollama log line, shortened to what it says: msg and error */
static char *log_line_tidy(const char *line)
{
    char *msg = logfmt_value(line, "msg"), *err = logfmt_value(line, "error");
    char *r;

    if (!msg && !err)
        return g_strdup(line);
    r = g_strdup_printf("%s%s%s", msg ? msg : "", msg && err ? ": " : "",
                        err ? err : "");
    g_free(msg);
    g_free(err);
    return r;
}

/* The line of Ollama's own log (systemd journal, the service its install
 * script sets up) that says what went wrong in the last minutes, if the
 * journal can be read: a panic, a killed runner, an out-of-memory. */
static char *ollama_log_reason(void)
{
    static const char *const keys[] = {     /* most telling first */
        "panic", "out of memory", "signal: killed", "sigsegv", "sigabrt",
        "cuda error", "ggml_assert", "fatal", "terminated", "level=error", NULL
    };
    static const char *const unit[][2] = {
        { "-u", "ollama" }, { "--user-unit", "ollama" }
    };
    char *jc = g_find_program_in_path("journalctl"), *found = NULL;
    guint u;

    if (!jc)
        return NULL;
    g_free(jc);
    for (u = 0; u < G_N_ELEMENTS(unit) && !found; u++) {
        const char *argv[] = { "journalctl", unit[u][0], unit[u][1], "--since",
                               "-5min", "-o", "cat", "--no-pager", "-n", "300",
                               NULL };
        GBytes *out = NULL;

        if (run_tool(argv, NULL, 4, NULL, &out, NULL) == 0 && out) {
            gsize n = 0;
            const char *d = g_bytes_get_data(out, &n);
            char *txt = g_utf8_make_valid(d ? d : "", (gssize)n);
            char **lines = g_strsplit(txt, "\n", -1);
            int i, best = -1, rank = G_N_ELEMENTS(keys);

            for (i = 0; lines[i]; i++) {
                char *low = g_ascii_strdown(lines[i], -1);
                int k;

                for (k = 0; keys[k] && !strstr(low, keys[k]); k++)
                    ;
                if (keys[k] && k <= rank) {  /* the worst, and the latest of those */
                    rank = k;
                    best = i;
                }
                g_free(low);
            }
            if (best >= 0) {
                char *tidy = log_line_tidy(g_strstrip(lines[best]));

                found = utf8_clip(tidy, 220);
                g_free(tidy);
            }
            g_strfreev(lines);
            g_free(txt);
        }
        if (out)
            g_bytes_unref(out);
    }
    return found;
}

/* Ollama sends arguments as an object; some builds send a JSON string */
static char *tool_arg(JsonObject *fn, const char *name)
{
    JsonNode *n;
    JsonObject *args;
    const char *s;

    if (!fn || !json_object_has_member(fn, "arguments"))
        return NULL;
    n = json_object_get_member(fn, "arguments");
    if (JSON_NODE_HOLDS_OBJECT(n)) {
        args = json_node_get_object(n);
        s = j_str(args, name);
        return s ? g_strdup(s) : NULL;
    }
    if (JSON_NODE_HOLDS_VALUE(n)) {
        JsonNode *parsed = parse_json_node(json_node_get_string(n));
        char *out = NULL;

        if (parsed && JSON_NODE_HOLDS_OBJECT(parsed)) {
            s = j_str(json_node_get_object(parsed), name);
            out = s ? g_strdup(s) : NULL;
        }
        if (parsed)
            json_node_unref(parsed);
        return out;
    }
    return NULL;
}

/* {"results":[{title,url,content}…]} -> text for the model, and the
 * URLs for the transcript */
static char *format_search(const char *body, GString *trail)
{
    JsonParser *jp = json_parser_new();
    GString *out = g_string_new(NULL);
    JsonNode *rn;
    JsonArray *res = NULL;
    guint i;

    if (json_parser_load_from_data(jp, body ? body : "", -1, NULL)) {
        rn = json_parser_get_root(jp);
        if (rn && JSON_NODE_HOLDS_OBJECT(rn))
            res = j_arr(json_node_get_object(rn), "results");
    }
    if (!res || json_array_get_length(res) == 0) {
        g_object_unref(jp);
        g_string_free(out, TRUE);
        return g_strdup("No results.");
    }
    for (i = 0; i < json_array_get_length(res); i++) {
        JsonObject *r = json_array_get_object_element(res, i);
        const char *title = j_str(r, "title");
        const char *url = j_str(r, "url");
        const char *content = j_str(r, "content");

        g_string_append_printf(out, "%u. %s\n   %s\n", i + 1,
                               title ? title : "(untitled)",
                               url ? url : "");
        if (content && *content)
            g_string_append_printf(out, "   %s\n", content);
        if (trail && url)
            g_string_append_printf(trail, "\n   %s", url);
        if (out->len > TOOL_RESULT_CAP)
            break;
    }
    if (out->len > TOOL_RESULT_CAP) {
        g_string_truncate(out, TOOL_RESULT_CAP);
        g_string_append(out, "\n… (truncated)");
    }
    g_object_unref(jp);
    return g_string_free(out, FALSE);
}

/* {"title","content","links"} -> text for the model */
static char *format_fetch(const char *body)
{
    JsonParser *jp = json_parser_new();
    GString *out = g_string_new(NULL);
    JsonNode *rn;
    JsonObject *o = NULL;

    if (json_parser_load_from_data(jp, body ? body : "", -1, NULL)) {
        rn = json_parser_get_root(jp);
        if (rn && JSON_NODE_HOLDS_OBJECT(rn))
            o = json_node_get_object(rn);
    }
    if (!o) {
        g_object_unref(jp);
        g_string_free(out, TRUE);
        return g_strdup("The page could not be read.");
    }
    if (j_str(o, "title"))
        g_string_append_printf(out, "%s\n\n", j_str(o, "title"));
    if (j_str(o, "content"))
        g_string_append(out, j_str(o, "content"));
    if (out->len > TOOL_RESULT_CAP) {
        g_string_truncate(out, TOOL_RESULT_CAP);
        g_string_append(out, "\n… (truncated)");
    }
    if (!out->len)
        g_string_append(out, "The page was empty.");
    g_object_unref(jp);
    return g_string_free(out, FALSE);
}

/* A turn that ends while the model's tool call is unanswered would be
 * replayed as an unanswered call, which Ollama rejects, so the request
 * is taken back out of the history. */
static void history_drop_dangling_tool_call(App *app)
{
    guint n = app->history->len;
    Msg *last = n ? g_ptr_array_index(app->history, n - 1) : NULL;

    if (last && last->tool_calls)
        g_ptr_array_remove_index(app->history, n - 1);
}

static void search_job_free(SearchJob *j)
{
    if (!j)
        return;
    if (j->results)
        g_ptr_array_unref(j->results);
    if (j->trail)
        g_string_free(j->trail, TRUE);
    g_free(j->key);
    g_free(j->calls);
    g_free(j->err);
    g_free(j);
}

static gboolean search_done_idle(gpointer data)
{
    SearchJob *j = data;
    App *app = j->app;
    guint i;

    if (j->thread) {
        g_thread_join(j->thread);
        j->thread = NULL;
    }
    if (app->search_job == j)
        app->search_job = NULL;
    if (app->closing) {
        search_job_free(j);
        return G_SOURCE_REMOVE;
    }
    asst_wait_end(app);

    if (g_atomic_int_get(&j->cancel)) {
        app->busy = FALSE;
        history_drop_dangling_tool_call(app);
        chat_note(app, "stopped", FALSE);
        set_status(app, "stopped");
        turn_finish_ui(app);
        search_job_free(j);
        return G_SOURCE_REMOVE;
    }
    if (j->err) {
        char *note = g_strdup_printf("✕ web search failed: %s — answering "
                                     "without it", j->err);

        chat_note(app, note, TRUE);
        g_free(note);
    }
    if (j->trail && j->trail->len)
        chat_note(app, j->trail->str, FALSE);

    /* Nothing ran: resending would leave the model's own tool call
     * unanswered, which Ollama rejects. End the turn instead. */
    if (!j->results || j->results->len == 0) {
        app->busy = FALSE;
        history_drop_dangling_tool_call(app);
        if (!j->err)
            chat_note(app, "✕ the model asked for a tool this client does "
                           "not run — nothing was searched", TRUE);
        set_status(app, "web search produced nothing");
        turn_finish_ui(app);
        search_job_free(j);
        return G_SOURCE_REMOVE;
    }

    /* the results become tool turns; the model is asked again */
    for (i = 0; j->results && i < j->results->len; i++)
        g_ptr_array_add(app->history,
                        msg_ref(g_ptr_array_index(j->results, i)));

    if (!app->cur_box)
        asst_begin(app);
    asst_wait_begin(app);
    set_status(app, "searched the web — asking the model again (%u of %u)…",
               app->tool_rounds, MAX_TOOL_ROUNDS);
    start_request(app, 0);
    search_job_free(j);
    return G_SOURCE_REMOVE;
}

static gpointer search_thread(gpointer data)
{
    SearchJob *j = data;
    JsonNode *calls = parse_json_node(j->calls);
    JsonArray *arr = (calls && JSON_NODE_HOLDS_ARRAY(calls))
                     ? json_node_get_array(calls) : NULL;
    guint i;

    for (i = 0; arr && i < json_array_get_length(arr); i++) {
        JsonObject *call = json_array_get_object_element(arr, i);
        JsonObject *fn = j_obj(call, "function");
        const char *name = fn ? j_str(fn, "name") : NULL;
        char *query, *body, *result = NULL, *err = NULL, *req;
        long code = 0;
        gboolean fetch;

        if (g_atomic_int_get(&j->cancel))
            break;
        if (!name)
            continue;
        fetch = !g_strcmp0(name, "web_fetch");
        query = tool_arg(fn, fetch ? "url" : "query");
        if (!query || !*query) {
            g_free(query);
            g_ptr_array_add(j->results, msg_new_tool_result(name,
                "The call had no usable argument. Say so and carry on."));
            continue;
        }
        {   /* the request body, built with json-glib so quoting is safe */
            JsonObject *o = json_object_new();
            JsonNode *n = json_node_new(JSON_NODE_OBJECT);

            if (fetch) {
                json_object_set_string_member(o, "url", query);
            } else {
                json_object_set_string_member(o, "query", query);
                json_object_set_int_member(o, "max_results",
                                           OLLAMA_SEARCH_MAX);
            }
            json_node_take_object(n, o);
            req = j_ser(n);
            json_node_unref(n);
        }
        g_string_append_printf(j->trail, "%s🔎 %s: %s",
                               j->trail->len ? "\n" : "",
                               fetch ? "fetched" : "searched", query);
        body = http_post_json(fetch ? OLLAMA_FETCH_URL : OLLAMA_SEARCH_URL,
                              req, j->key, &j->cancel, &code, &err);
        g_free(req);

        if (!body) {
            if (!j->err && !g_atomic_int_get(&j->cancel))
                j->err = g_strdup(err ? err : "network error");
            result = g_strdup_printf("The search could not be run (%s). "
                                     "Answer from what you know and say "
                                     "that you could not search.",
                                     err ? err : "network error");
        } else if (code == 401 || code == 403) {
            if (!j->err)
                j->err = g_strdup_printf("ollama.com rejected the API key "
                                         "(HTTP %ld)", code);
            result = g_strdup("The search service rejected the API key.");
        } else if (code >= 400) {
            char *msg = body_error(body, strlen(body));

            if (!j->err)
                j->err = g_strdup_printf("HTTP %ld%s%s", code,
                                         msg ? ": " : "", msg ? msg : "");
            result = g_strdup_printf("The search failed with HTTP %ld.", code);
            g_free(msg);
        } else {
            result = fetch ? format_fetch(body)
                           : format_search(body, j->trail);
        }
        g_ptr_array_add(j->results, msg_new_tool_result(name, result));
        g_free(result);
        g_free(err);
        g_free(body);
        g_free(query);
    }
    if (calls)
        json_node_unref(calls);
    g_idle_add(search_done_idle, j);
    return NULL;
}

/* called from worker_done_idle: run what the model asked for */
static void search_start(App *app, const char *calls, const char *key)
{
    SearchJob *j = g_new0(SearchJob, 1);

    j->app = app;
    j->key = g_strdup(key);
    j->calls = g_strdup(calls);
    j->results = g_ptr_array_new_with_free_func(msg_unref);
    j->trail = g_string_new(NULL);
    app->search_job = j;
    app->busy = TRUE;                      /* the turn is still running */
    set_status(app, "searching the web…");
    j->thread = g_thread_new("web-search", search_thread, j);
}

/* ---- "Check": what is available for this provider and model ------- */

static void probe_job_free(ProbeJob *j)
{
    if (!j)
        return;
    g_free(j->model);
    g_free(j->host);
    g_free(j->key);
    g_free(j->verdict);
    g_free(j);
}

static gboolean probe_done_idle(gpointer data)
{
    ProbeJob *j = data;
    App *app = j->app;

    if (j->thread) {
        g_thread_join(j->thread);
        j->thread = NULL;
    }
    if (app->probe_job == j)
        app->probe_job = NULL;
    if (!app->closing) {
        gtk_widget_set_sensitive(app->web_check_btn, TRUE);
        gtk_label_set_text(GTK_LABEL(app->web_label), j->verdict);
        gtk_widget_set_visible(app->web_label, TRUE);
        if (j->ok)
            gtk_widget_remove_css_class(app->web_label, "note-error");
        else
            gtk_widget_add_css_class(app->web_label, "note-error");
        set_status(app, "web search check: %s",
                   j->ok ? "available" : "not available");
    }
    probe_job_free(j);
    return G_SOURCE_REMOVE;
}

/* Only Ollama can be probed for real: its search is a separate service
 * with its own key, and whether the model can call tools at all is in
 * /api/show. The hosted providers are answered from their own rules —
 * sending a dummy turn there would cost tokens. */
static gpointer probe_thread(gpointer data)
{
    ProbeJob *j = data;
    GString *v = g_string_new(NULL);
    char *err = NULL, *body;
    long code = 0;

    if (j->id != PROV_OLLAMA) {
        g_string_append(v, "nothing to probe for this provider");
        j->ok = TRUE;
        goto out;
    }

    /* 1. does the model accept tool calls? */
    {
        JsonObject *o = json_object_new();
        JsonNode *n = json_node_new(JSON_NODE_OBJECT);
        char *req, *url, *base;

        json_object_set_string_member(o, "model",
                                      j->model ? j->model : "");
        json_node_take_object(n, o);
        req = j_ser(n);
        json_node_unref(n);
        base = strip_host(j->host, prov_get(PROV_OLLAMA)->default_host);
        url = g_strdup_printf("%s/api/show", base);
        body = http_post_json(url, req, NULL, &j->cancel, &code, &err);
        if (!body) {
            g_string_append_printf(v, "Ollama unreachable: %s",
                                   err ? err : "network error");
            g_free(err);
            err = NULL;
        } else if (code >= 400) {
            g_string_append_printf(v, "Ollama does not know this model "
                                      "(HTTP %ld)", code);
        } else {
            /* read "tools" out of the capabilities list only: the word
             * also turns up in chat templates */
            const char *caps = strstr(body, "\"capabilities\"");

            if (caps && strstr(caps, "\"tools\"")) {
                g_string_append(v, "model: takes tool calls");
                j->ok = TRUE;
            } else if (caps) {
                g_string_append(v, "model: does NOT list tool support — it "
                                   "would answer without searching");
            } else {
                g_string_append(v, "model: this Ollama build reports no "
                                   "capabilities, so tool support is "
                                   "unknown");
                j->ok = TRUE;
            }
        }
        g_free(body);
        g_free(url);
        g_free(base);
        g_free(req);
    }

    if (g_atomic_int_get(&j->cancel))
        goto out;

    /* 2. does the search service answer with this key? */
    if (!j->key || !*j->key) {
        g_string_append(v, "\nsearch: no ollama.com API key given");
        j->ok = FALSE;
        goto out;
    }
    body = http_post_json(OLLAMA_SEARCH_URL,
                          "{\"query\":\"ollama\",\"max_results\":1}",
                          j->key, &j->cancel, &code, &err);
    if (!body) {
        g_string_append_printf(v, "\nsearch: unreachable (%s)",
                               err ? err : "network error");
        j->ok = FALSE;
    } else if (code == 401 || code == 403) {
        g_string_append_printf(v, "\nsearch: key rejected (HTTP %ld)", code);
        j->ok = FALSE;
    } else if (code >= 400) {
        g_string_append_printf(v, "\nsearch: HTTP %ld", code);
        j->ok = FALSE;
    } else {
        g_string_append(v, "\nsearch: ollama.com answers");
    }
    g_free(body);
out:
    g_free(err);
    j->verdict = g_string_free(v, FALSE);
    g_idle_add(probe_done_idle, j);
    return NULL;
}

/* ================================================================== */
/*  worker thread: streaming / non-streaming request                  */
/* ================================================================== */

static void worker_unref(Worker *wd)
{
    if (!g_atomic_int_dec_and_test(&wd->refs))
        return;
    prov_parser_free(wd->parser);
    prov_request_free(wd->req);
    if (wd->hist)
        g_ptr_array_unref(wd->hist);
    g_free(wd->host);
    g_free(wd->model);
    g_free(wd->key);
    g_string_free(wd->pending, TRUE);
    g_string_free(wd->full, TRUE);
    g_string_free(wd->line_txt, TRUE);
    g_string_free(wd->line_thk, TRUE);
    g_string_free(wd->q_text, TRUE);
    g_string_free(wd->q_think, TRUE);
    g_mutex_clear(&wd->q_lock);
    g_free(wd->error);
    g_free(wd->qkey);
    g_free(wd->tool_calls);
    g_free(wd);
}

static Worker *worker_new(App *app, ProvId prov, gboolean stream)
{
    Worker *wd = g_new0(Worker, 1);

    wd->app = app;
    wd->prov = prov;
    wd->stream = stream;
    wd->refs = 1;                          /* dropped by worker_done_idle */
    wd->parser = prov_parser_new(prov);
    wd->pending = g_string_new(NULL);
    wd->full = g_string_new(NULL);
    wd->line_txt = g_string_new(NULL);
    wd->line_thk = g_string_new(NULL);
    wd->q_text = g_string_new(NULL);
    wd->q_think = g_string_new(NULL);
    g_mutex_init(&wd->q_lock);
    return wd;
}

/* main thread: render everything queued since the last flush */
static void worker_drain(Worker *wd)
{
    App *app = wd->app;
    char *think = NULL, *text = NULL;

    g_mutex_lock(&wd->q_lock);
    if (wd->q_think->len) {
        think = g_strndup(wd->q_think->str, wd->q_think->len);
        g_string_truncate(wd->q_think, 0);
    }
    if (wd->q_text->len) {
        text = g_strndup(wd->q_text->str, wd->q_text->len);
        g_string_truncate(wd->q_text, 0);
    }
    wd->q_scheduled = FALSE;
    g_mutex_unlock(&wd->q_lock);

    if ((think || text) && !app->closing) {
        if (!app->cur_box)
            asst_begin(app);
        if (!wd->t_first) {
            wd->t_first = g_get_monotonic_time();
            asst_wait_end(app);
            if (wd->stream)
                set_status(app, "streaming… first token after %.2f s",
                           (double)(wd->t_first - wd->t_start) / 1e6);
        }
        app->cur_has_content = TRUE;
        if (think) {
            if (!app->cur_think_buf)
                asst_think(app);
            buf_append(app->cur_think_buf, think);
            if (strchr(think, '\n'))       /* a line is complete: format it */
                render_scan(app, app->cur_think_buf, FALSE);
        }
        if (text) {
            if (!app->cur_text_buf)
                asst_text(app);
            buf_append(app->cur_text_buf, text);
            g_string_append(app->reply_acc, text);
            if (strchr(text, '\n'))
                render_scan(app, app->cur_text_buf, FALSE);
        }
    }
    g_free(think);
    g_free(text);
}

static gboolean flush_idle(gpointer data)
{
    Worker *wd = data;

    worker_drain(wd);
    worker_unref(wd);
    return G_SOURCE_REMOVE;
}

/* worker thread: queue a delta; at most one flush idle is ever pending */
static void push_delta(Worker *wd, const GString *think, const GString *text)
{
    gboolean schedule;

    if ((think && think->len) || (text && text->len))
        wd->got_text = TRUE;               /* worker thread: read there */
    g_mutex_lock(&wd->q_lock);
    if (think && think->len)
        g_string_append_len(wd->q_think, think->str, (gssize)think->len);
    if (text && text->len)
        g_string_append_len(wd->q_text, text->str, (gssize)text->len);
    schedule = !wd->q_scheduled;
    wd->q_scheduled = TRUE;
    g_mutex_unlock(&wd->q_lock);
    if (schedule) {
        g_atomic_int_inc(&wd->refs);
        g_idle_add(flush_idle, wd);
    }
}

/* the controls back to their resting state at the end of a turn */
static void turn_finish_ui(App *app)
{
    gtk_spinner_stop(GTK_SPINNER(app->spinner));
    gtk_widget_set_sensitive(app->send_btn, TRUE);
    gtk_widget_set_sensitive(app->stop_btn, FALSE);
    app->continuing = FALSE;
    render_finish_bubble(app);
    asst_drop_if_empty(app);
    app->cur_box = NULL;
    app->cur_anchor = NULL;
    app->cur_think_buf = app->cur_text_buf = NULL;
}

/* The finished reply goes into the history. A continuation is merged
 * into the assistant turn it extends and the nudge that asked for it
 * is dropped, so the history (and "Save chat"/"Save code") see one
 * uninterrupted reply. */
static void history_absorb_reply(App *app)
{
    guint n = app->history->len;
    Msg *last = n ? g_ptr_array_index(app->history, n - 1) : NULL;

    if (app->continuing && last && !g_strcmp0(last->role, "user") &&
        !g_strcmp0(last->text, CONTINUE_PROMPT)) {
        g_ptr_array_remove_index(app->history, n - 1);
        n--;
        last = n ? g_ptr_array_index(app->history, n - 1) : NULL;
        if (last && !g_strcmp0(last->role, "assistant")) {
            Msg *joined = msg_new("assistant", NULL);

            g_free(joined->text);
            joined->text = g_strconcat(last->text, app->reply_acc->str, NULL);
            g_ptr_array_index(app->history, n - 1) = joined;
            msg_unref(last);
            return;
        }
    }
    g_ptr_array_add(app->history, msg_new("assistant", app->reply_acc->str));
}

/* Ollama: keep the context this model ran with (later turns start there,
 * so it is not reloaded for a smaller one) and its trained limit, and say
 * so, once a turn, when the conversation did not fit: Ollama itself cuts
 * the front of the prompt without telling anyone. */
static void ctx_remember(App *app, Worker *wd)
{
    ProvRequest *r = wd->req;
    gint64 have;
    char *note;

    if (wd->prov != PROV_OLLAMA || !r)
        return;
    if (wd->ctx_max_found)
        g_hash_table_replace(app->ctx_max, g_strdup(wd->qkey),
                             GINT_TO_POINTER(wd->ctx_max_found));
    if (r->num_ctx > GPOINTER_TO_INT(g_hash_table_lookup(app->ctx_used, wd->qkey)))
        g_hash_table_replace(app->ctx_used, g_strdup(wd->qkey),
                             GINT_TO_POINTER(r->num_ctx));
    have = r->num_ctx > 0 ? r->num_ctx : OLLAMA_SERVER_CTX;
    if (r->ctx_need <= have || app->ctx_warned)
        return;
    app->ctx_warned = TRUE;
    if (wd->gp.num_ctx < 0)
        note = g_strdup_printf("✕ this conversation needs about %lld tokens, "
            "but %s holds at most %lld: Ollama silently drops what does not "
            "fit, from the start. Ask about one part of the document at a "
            "time, start a new chat, or use a model with a longer context.",
            (long long)r->ctx_need, wd->model, (long long)have);
    else if (wd->gp.num_ctx > 0)
        note = g_strdup_printf("✕ this conversation needs about %lld tokens, "
            "but Context is set to %lld: Ollama silently drops what does not "
            "fit, from the start. Set Context to auto (or a larger number) "
            "under Parameters.", (long long)r->ctx_need, (long long)have);
    else
        note = g_strdup_printf("✕ this conversation needs about %lld tokens, "
            "but Context is empty, so Ollama uses its own default (4096 "
            "tokens below 24 GiB of VRAM) and silently drops the rest, from "
            "the start. Set Context to auto under Parameters.",
            (long long)r->ctx_need);
    chat_note(app, note, TRUE);
    g_free(note);
}

/* after a broken connection: is another try worth it? Not when Ollama is
 * gone; once only when it crashed and came back (the same request may
 * well bring it down again) */
static gboolean net_retry_ok(App *app, const Worker *wd)
{
    guint max = MAX_NET_RETRIES;

    if (!wd->conn_lost || wd->cancelled)
        return FALSE;
    if (wd->prov == PROV_OLLAMA) {
        if (wd->server == SERVER_DOWN)
            return FALSE;
        if (wd->server == SERVER_BACK)
            max = 1;
    }
    return app->net_retries < max;
}

static gboolean worker_done_idle(gpointer data)
{
    Worker *wd = data;
    App *app = wd->app;
    gboolean was_cont, truncated, cont_on;
    gint64 now = g_get_monotonic_time();

    if (wd->thread) {                      /* it is returning right now */
        g_thread_join(wd->thread);
        wd->thread = NULL;
    }
    worker_drain(wd);                      /* whatever is still queued */
    if (app->worker == wd)
        app->worker = NULL;
    app->busy = FALSE;
    if (app->closing) {
        worker_unref(wd);
        return G_SOURCE_REMOVE;
    }
    was_cont = app->continuing;
    ctx_remember(app, wd);

    /* the API refused a parameter or the output-token value: remember
     * that for this model and resend the same turn (each pass must learn
     * something; the retry counter bounds the loop) */
    if (wd->error && !wd->cancelled && !app->reply_acc->len &&
        (wd->http_code == 400 || wd->http_code == 422) &&
        wd->retries < MAX_ADAPT_RETRIES &&
        gtk_check_button_get_active(GTK_CHECK_BUTTON(app->adapt_cb))) {
        int cap = rejection_cap(wd->error, wd->req->max_sent);
        char *note = NULL;

        if (cap > 0) {
            char *msg = utf8_clip(wd->error, 160);

            note = g_strdup_printf("⟳ adapting request (output limit %d "
                                   "tokens for this model): %s", cap, msg);
            g_free(msg);
            caps_learn(app, wd->qkey, (guint)cap);
        } else {
            guint add = classify_rejection(wd->prov, wd->error,
                                           wd->req->sent, wd->quirks);

            if (add) {
                char *names = quirk_names(add), *msg = utf8_clip(wd->error, 160);

                note = g_strdup_printf("⟳ adapting request (%s): %s", names, msg);
                g_free(msg);
                quirks_learn(app, wd->qkey, add);
                g_free(names);
            }
        }
        if (note) {
            asst_drop_if_empty(app);       /* the note goes above the reply */
            chat_note(app, note, FALSE);
            g_free(note);
            if (!app->cur_box)
                asst_begin(app);
            asst_wait_begin(app);
            start_request(app, wd->retries + 1);
            worker_unref(wd);
            return G_SOURCE_REMOVE;
        }
    }
    /* the connection broke before anything came: send the same turn
     * again (the user's message, or the continuation nudge, is still the
     * last entry of the history) */
    if (!app->reply_acc->len && net_retry_ok(app, wd)) {
        const char *why = wd->server == SERVER_BACK
            ? "Ollama went away before the reply began and is back"
            : "the connection was closed before the reply began";
        char *t;

        app->net_retries++;
        if (app->cur_box && app->cur_has_content) {  /* thinking came: keep it */
            asst_wait_end(app);
            t = g_strdup_printf("⟳ sent again — %s", why);
            asst_continue_marker(app, t);
        } else {
            asst_drop_if_empty(app);
            t = g_strdup_printf("⟳ %s — sending again", why);
            chat_note(app, t, FALSE);
            if (!app->cur_box)
                asst_begin(app);
        }
        g_free(t);
        asst_wait_begin(app);
        start_request(app, wd->retries);
        set_status(app, "connection lost — sending again (%u of %u)…",
                   app->net_retries, MAX_NET_RETRIES);
        worker_unref(wd);
        return G_SOURCE_REMOVE;
    }
    asst_wait_end(app);

    /* Ollama asked for a search: keep the turn open, run the tools and
     * resend. The partial text (often a "let me look that up") stays in
     * the bubble and in the history beside the calls, so the model sees
     * its own request when it is asked again. */
    if (wd->tool_calls && !wd->error && !wd->cancelled &&
        app->tool_rounds < MAX_TOOL_ROUNDS) {
        app->tool_rounds++;
        g_ptr_array_add(app->history,
                        msg_new_tool_request(app->reply_acc->str,
                                             wd->tool_calls));
        g_string_truncate(app->reply_acc, 0);
        asst_wait_begin(app);
        search_start(app, wd->tool_calls, wd->key);
        worker_unref(wd);
        return G_SOURCE_REMOVE;
    }
    if (wd->tool_calls && !wd->error && !wd->cancelled &&
        !app->reply_acc->len) {
        chat_note(app, "✕ the model kept asking to search after "
                       "4 rounds — stopping here", TRUE);
    }

    if (app->reply_acc->len) {
        Msg *reply;

        history_absorb_reply(app);
        reply = g_ptr_array_index(app->history, app->history->len - 1);
        if (!gtk_widget_get_sensitive(app->code_btn)) {
            GPtrArray *cb = extract_code(reply->text);

            gtk_widget_set_sensitive(app->code_btn, cb->len > 0);
            g_ptr_array_unref(cb);
        }
        app->requests++;
        if (wd->in_tok > 0)
            app->total_in += wd->in_tok;
        if (wd->out_tok > 0)
            app->total_out += wd->out_tok;
    } else if (app->history->len &&
               !g_strcmp0(((Msg *)g_ptr_array_index(app->history,
                                app->history->len - 1))->role, "user")) {
        /* the failed turn — or the continuation nudge, which leaves the
         * partial reply in place */
        g_ptr_array_remove_index(app->history, app->history->len - 1);
    }

    if (app->cur_text_buf)
        buf_rstrip(app->cur_text_buf);
    if (app->cur_think_buf)
        buf_rstrip(app->cur_think_buf);

    /* the connection broke mid-reply: what came is kept (above), and the
     * model is asked to go on from there, as after the token limit */
    if (app->reply_acc->len && app->cur_box && net_retry_ok(app, wd)) {
        app->net_retries++;
        asst_continue_marker(app, wd->server == SERVER_BACK
            ? "⟳ resumed — Ollama went away mid-reply and came back"
            : "⟳ resumed — the connection was lost mid-reply");
        asst_wait_begin(app);
        g_ptr_array_add(app->history, msg_new("user", CONTINUE_PROMPT));
        app->continuing = TRUE;
        start_request(app, 0);
        set_status(app, "connection lost — resuming (%u of %u)…",
                   app->net_retries, MAX_NET_RETRIES);
        worker_unref(wd);
        return G_SOURCE_REMOVE;
    }

    /* cut off by the token limit: keep going in the same bubble */
    truncated = wd->truncated && !wd->error && !wd->cancelled &&
                app->reply_acc->len > 0;
    cont_on = gtk_check_button_get_active(GTK_CHECK_BUTTON(app->cont_cb));
    if (truncated && cont_on && app->cur_box &&
        app->cont_count < MAX_CONTINUES) {
        app->cont_count++;
        asst_continue_marker(app, "⟳ continued — the previous part hit the "
                                  "output-token limit");
        asst_wait_begin(app);
        g_ptr_array_add(app->history, msg_new("user", CONTINUE_PROMPT));
        app->continuing = TRUE;
        start_request(app, 0);
        set_status(app, "token limit reached — continuing (%u of %u)…",
                   app->cont_count, MAX_CONTINUES);
        worker_unref(wd);
        return G_SOURCE_REMOVE;
    }

    turn_finish_ui(app);

    if (wd->error) {
        char *tries = (wd->conn_lost && app->net_retries)
            ? g_strdup_printf(" — gave up after %u resend%s", app->net_retries,
                              app->net_retries == 1 ? "" : "s")
            : g_strdup("");
        char *note = g_strdup_printf(
            app->reply_acc->len ? "✕ %s%s — what arrived was kept"
            : was_cont ? "✕ %s%s — the continuation failed; the partial reply "
                         "was kept"
                       : "✕ %s%s — this turn was not kept in the history",
            wd->error, tries);

        g_free(tries);

        chat_note(app, note, TRUE);
        g_free(note);
        if (wd->conn_lost) {
            set_status(app, "failed: connection lost");
        } else {
            char *msg = utf8_clip(wd->error, 100);

            set_status(app, "failed: %s", msg);
            g_free(msg);
        }
    } else if (wd->cancelled) {
        chat_note(app, "stopped", FALSE);
        set_status(app, "stopped");
    } else if (app->reply_acc->len) {
        if (truncated) {
            char *note = cont_on
                ? g_strdup_printf("✂ still cut off by the token limit after "
                                  "%u continuations", app->cont_count)
                : g_strdup("✂ reply cut off by the token limit — raise "
                           "Max tokens or enable Auto-continue");

            chat_note(app, note, TRUE);
            g_free(note);
        }
        /* timing: whole turn, wait for the first delta, generation rate */
        {
            double total = (double)(now - app->t_turn) / 1e6;
            double gen = wd->t_first ? (double)(now - wd->t_first) / 1e6 : 0.0;
            GString *t = g_string_new(NULL);

            g_string_append_printf(t, "%.1f s", total);
            if (wd->stream && wd->t_first)
                g_string_append_printf(t, " · first token %.2f s",
                    (double)(wd->t_first - wd->t_start) / 1e6);
            if (wd->stream && wd->out_tok > 0 && gen > 0.05)
                g_string_append_printf(t, " · %.1f tok/s",
                                       (double)wd->out_tok / gen);
            if (wd->prov == PROV_OLLAMA && wd->req && wd->req->num_ctx > 0)
                g_string_append_printf(t, " · context %d", wd->req->num_ctx);
            set_status(app,
                "done%s · %s · in %lld / out %lld tok · totals %lld/%lld · "
                "replies %lld",
                app->cont_count ? " (continued)" : "", t->str,
                (long long)wd->in_tok, (long long)wd->out_tok,
                (long long)app->total_in, (long long)app->total_out,
                (long long)app->requests);
            g_string_free(t, TRUE);
        }
    } else {
        set_status(app, "empty reply");
    }
    worker_unref(wd);
    return G_SOURCE_REMOVE;
}

static void worker_feed_line(Worker *wd, const char *line)
{
    g_string_truncate(wd->line_txt, 0);
    g_string_truncate(wd->line_thk, 0);
    if (!prov_parser_feed(wd->parser, line, wd->line_txt, wd->line_thk)) {
        g_free(wd->error);
        wd->error = g_strdup(prov_parser_error(wd->parser));
    } else if (wd->line_txt->len || wd->line_thk->len) {
        push_delta(wd, wd->line_thk, wd->line_txt);
    }
}

static size_t worker_write(char *ptr, size_t size, size_t nmemb, void *ud)
{
    Worker *wd = ud;
    gsize total = size * nmemb, start = 0;
    char *nl;

    if (g_atomic_int_get(&wd->cancel)) {
        wd->cancelled = TRUE;
        return 0;                          /* abort the transfer */
    }
    if (!wd->stream) {                     /* parsed as a whole at the end */
        g_string_append_len(wd->full, ptr, (gssize)total);
        return total;
    }
    if (wd->full->len < ERR_BODY_CAP)      /* bounded copy for error reports */
        g_string_append_len(wd->full, ptr,
                            (gssize)MIN(total, ERR_BODY_CAP - wd->full->len));

    /* split complete lines in place; shift the buffer once per chunk */
    g_string_append_len(wd->pending, ptr, (gssize)total);
    while (!wd->error &&
           (nl = memchr(wd->pending->str + start, '\n',
                        wd->pending->len - start)) != NULL) {
        gsize len = (gsize)(nl - (wd->pending->str + start));

        *nl = '\0';
        if (len && nl[-1] == '\r')
            nl[-1] = '\0';
        worker_feed_line(wd, wd->pending->str + start);
        start += len + 1;
    }
    if (start)
        g_string_erase(wd->pending, 0, (gssize)start);
    return wd->error ? 0 : total;          /* surface the error, stop reading */
}

/* lets Stop abort promptly even while no bytes are arriving */
static int worker_progress(void *ud, curl_off_t dltotal, curl_off_t dlnow,
                           curl_off_t ultotal, curl_off_t ulnow)
{
    Worker *wd = ud;

    (void)dltotal;
    (void)dlnow;
    (void)ultotal;
    (void)ulnow;
    if (g_atomic_int_get(&wd->cancel)) {
        wd->cancelled = TRUE;
        return 1;                          /* CURLE_ABORTED_BY_CALLBACK */
    }
    return 0;
}

typedef struct {
    Worker *wd;
    char   *text;
} WorkerStatus;

static gboolean worker_status_idle(gpointer data)
{
    WorkerStatus *ws = data;
    App *app = ws->wd->app;

    if (!app->closing && app->worker == ws->wd)
        set_status(app, "%s", ws->text);
    worker_unref(ws->wd);
    g_free(ws->text);
    g_free(ws);
    return G_SOURCE_REMOVE;
}

/* a line for the status bar, from the worker thread */
static void worker_status(Worker *wd, const char *text)
{
    WorkerStatus *ws = g_new(WorkerStatus, 1);

    g_atomic_int_inc(&wd->refs);
    ws->wd = wd;
    ws->text = g_strdup(text);
    g_idle_add(worker_status_idle, ws);
}

/* transfer errors that mean the connection broke under the request */
static gboolean net_dropped(CURLcode rc)
{
    return rc == CURLE_PARTIAL_FILE || rc == CURLE_RECV_ERROR ||
           rc == CURLE_SEND_ERROR || rc == CURLE_GOT_NOTHING ||
           rc == CURLE_HTTP2 || rc == CURLE_HTTP2_STREAM;
}

/* Ollama after the stream broke: still there, gone and back (a crash or
 * a restart; systemd brings it back within seconds), or gone */
static int ollama_after_drop(Worker *wd, const char *base)
{
    gint64 end = g_get_monotonic_time() + (gint64)OLLAMA_BACK_WAIT_MS * 1000;

    if (ollama_answers(base))
        return SERVER_UP;
    worker_status(wd, "the connection to Ollama broke — waiting for it to "
                      "come back…");
    while (g_get_monotonic_time() < end && !g_atomic_int_get(&wd->cancel)) {
        g_usleep(500 * 1000);
        if (ollama_answers(base))
            return SERVER_BACK;
    }
    return SERVER_DOWN;
}

/* what to tell about a broken connection, with what could be found out */
static char *conn_lost_text(const Worker *wd, CURLcode rc, const char *base,
                            const char *log)
{
    GString *g = g_string_new(wd->got_text
        ? "the connection was closed before the reply was complete"
        : "the connection was closed before any reply came");
    int ctx = wd->req ? wd->req->num_ctx : 0;

    g_string_append_printf(g, " (%s)", curl_easy_strerror(rc));
    if (wd->prov != PROV_OLLAMA) {
        g_string_append(g, ". The provider ended the stream early; that is "
                           "usually temporary — send again");
        return g_string_free(g, FALSE);
    }
    if (wd->server == SERVER_DOWN)
        g_string_append_printf(g, ". Ollama stopped answering at %s and has "
                                  "not come back: it crashed or was stopped "
                                  "(start it: sudo systemctl start ollama)", base);
    else if (wd->server == SERVER_BACK)
        g_string_append(g, ". Ollama went away and came back: it crashed or "
                           "was restarted");
    else if (wd->server == SERVER_UP)
        g_string_append(g, ". Ollama itself kept answering: the stream was cut "
                           "on the way (a proxy, or a cloud model's upstream) "
                           "or by an error inside Ollama");
    if (log)
        g_string_append_printf(g, ". Its log says: %s", log);
    else if (host_is_local(base))
        g_string_append(g, ". Ollama's log has the reason: "
                           "sudo journalctl -u ollama -n 50 --no-pager");
    if (ctx >= 32768 && wd->server != SERVER_UP)
        g_string_append_printf(g, ". This request used a context of %d tokens, "
                                  "which takes far more memory than the "
                                  "default; if Ollama ran out of memory, set a "
                                  "smaller Context under Parameters", ctx);
    return g_string_free(g, FALSE);
}

static gpointer worker_thread(gpointer data)
{
    Worker *wd = data;
    struct curl_slist *hl = NULL;
    CURL *c;
    CURLM *m;
    CURLMcode mc = CURLM_OK;
    CURLMsg *msg;
    CURLcode rc = CURLE_RECV_ERROR;        /* until the transfer reports */
    int running = 0, left = 0;
    long code = 0;
    char **h;

    /* auto context: the model's trained limit, once per model */
    if (wd->prov == PROV_OLLAMA && wd->gp.num_ctx < 0 && wd->gp.ctx_max == 0) {
        wd->gp.ctx_max = ollama_model_ctx_max(wd->host, wd->model, &wd->cancel);
        wd->ctx_max_found = wd->gp.ctx_max;
    }
    /* Serialising the history (base64 images included) happens here, not
     * on the main loop, so the UI never waits for it. */
    wd->req = prov_build_request(wd->prov, wd->host, wd->model, wd->key,
                                 wd->stream, &wd->gp, wd->hist);
    g_ptr_array_unref(wd->hist);
    wd->hist = NULL;

    c = wd->curl;
    m = wd->multi;
    if (!c || !m) {
        wd->error = g_strdup("libcurl initialisation failed");
        goto finish;
    }
    /* Both handles outlive the request: live connections, the DNS cache
     * and TLS sessions are kept, so the next turn skips the TCP and TLS
     * handshakes. Reset only clears the per-request options. */
    curl_easy_reset(c);
    for (h = wd->req->headers; h && *h; h++)
        hl = curl_slist_append(hl, *h);
    curl_easy_setopt(c, CURLOPT_URL, wd->req->url);
    if (hl)
        curl_easy_setopt(c, CURLOPT_HTTPHEADER, hl);
    curl_easy_setopt(c, CURLOPT_POSTFIELDS, wd->req->body);
    curl_easy_setopt(c, CURLOPT_POSTFIELDSIZE_LARGE,
                     (curl_off_t)strlen(wd->req->body));
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, worker_write);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, wd);
    curl_easy_setopt(c, CURLOPT_XFERINFOFUNCTION, worker_progress);
    curl_easy_setopt(c, CURLOPT_XFERINFODATA, wd);
    curl_easy_setopt(c, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 15L);
    curl_easy_setopt(c, CURLOPT_TCP_KEEPALIVE, 1L);
    curl_easy_setopt(c, CURLOPT_USERAGENT, "ollama-gui/1.2");

    /* Driven through the multi interface so that Stop is noticed within
     * STOP_POLL_MS even while the server sends nothing (model loading,
     * long prompt evaluation). curl_easy_perform() only runs the progress
     * callback about once a second in that state. */
    curl_multi_add_handle(m, c);
    do {
        mc = curl_multi_perform(m, &running);
        if (mc == CURLM_OK && running)
            mc = curl_multi_poll(m, NULL, 0, STOP_POLL_MS, NULL);
        if (g_atomic_int_get(&wd->cancel))
            wd->cancelled = TRUE;
    } while (mc == CURLM_OK && running && !wd->cancelled);
    while ((msg = curl_multi_info_read(m, &left)) != NULL)
        if (msg->msg == CURLMSG_DONE && msg->easy_handle == c)
            rc = msg->data.result;
    curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
    wd->http_code = code;
    curl_multi_remove_handle(m, c);        /* mid-transfer: drops that connection */
    curl_easy_reset(c);                    /* forget hl, the body and wd */
    curl_slist_free_all(hl);
    if (mc != CURLM_OK && !wd->error && !wd->cancelled)
        wd->error = g_strdup_printf("network error: %s",
                                    curl_multi_strerror(mc));

    /* a final stream line without a trailing newline */
    if (wd->stream && rc == CURLE_OK && code < 400 && !wd->error &&
        wd->pending->len)
        worker_feed_line(wd, wd->pending->str);

    /* a broken connection: find out what happened to the server */
    if (!wd->error && !wd->cancelled && code < 400 && net_dropped(rc)) {
        char *base = strip_host(wd->host, prov_get(wd->prov)->default_host);
        char *log = NULL;

        wd->conn_lost = TRUE;
        if (wd->prov == PROV_OLLAMA) {
            wd->server = ollama_after_drop(wd, base);
            if (host_is_local(base))
                log = ollama_log_reason();
        }
        if (g_atomic_int_get(&wd->cancel))  /* Stop while waiting */
            wd->cancelled = TRUE;
        else
            wd->error = conn_lost_text(wd, rc, base, log);
        g_free(log);
        g_free(base);
    } else if (!wd->error && !wd->cancelled && rc == CURLE_COULDNT_CONNECT &&
               wd->prov == PROV_OLLAMA) {
        char *base = strip_host(wd->host, prov_get(wd->prov)->default_host);

        wd->error = g_strdup_printf("Ollama is not running at %s (%s): start it "
                                    "with sudo systemctl start ollama, or "
                                    "ollama serve", base, curl_easy_strerror(rc));
        g_free(base);
    }

    if (!wd->error && !wd->cancelled) {
        if (rc != CURLE_OK) {
            wd->error = g_strdup_printf("network error: %s",
                                        curl_easy_strerror(rc));
        } else if (code >= 400) {
            wd->error = body_error(wd->full->str, wd->full->len);
            if (!wd->error && wd->full->len) {
                char *msg = utf8_clip(wd->full->str, 300);

                wd->error = g_strdup_printf("HTTP %ld: %s", code, msg);
                g_free(msg);
            } else if (!wd->error) {
                wd->error = g_strdup_printf("HTTP %ld (empty body)", code);
            }
        } else if (!wd->stream) {
            GString *txt = g_string_new(NULL);
            GString *thk = g_string_new(NULL);
            char *err = NULL;

            if (prov_parse_body(wd->prov, wd->full->str, wd->full->len,
                                txt, thk, &wd->in_tok, &wd->out_tok,
                                &wd->truncated, &wd->tool_calls, &err))
                push_delta(wd, thk, txt);
            else
                wd->error = err;
            g_string_free(txt, TRUE);
            g_string_free(thk, TRUE);
        } else {
            prov_parser_usage(wd->parser, &wd->in_tok, &wd->out_tok);
            wd->truncated = prov_parser_truncated(wd->parser);
            wd->tool_calls = prov_parser_take_tool_calls(wd->parser);
        }
    }
finish:
    g_idle_add(worker_done_idle, wd);
    return NULL;
}

/* ================================================================== */
/*  model-list loading                                                */
/* ================================================================== */

static size_t models_write_cb(char *ptr, size_t s, size_t n, void *ud)
{
    g_string_append_len((GString *)ud, ptr, s * n);
    return s * n;
}

static int models_progress(void *ud, curl_off_t dltotal, curl_off_t dlnow,
                           curl_off_t ultotal, curl_off_t ulnow)
{
    ModelsJob *j = ud;

    (void)dltotal;
    (void)dlnow;
    (void)ultotal;
    (void)ulnow;
    return g_atomic_int_get(&j->cancel) ? 1 : 0;
}

static gboolean models_done_idle(gpointer data)
{
    ModelsJob *j = data;
    App *app = j->app;

    if (j->thread) {
        g_thread_join(j->thread);
        j->thread = NULL;
    }
    if (app->models_job == j)
        app->models_job = NULL;

    if (app->closing) {
        /* window already destroyed: just free the job */
    } else if (j->err) {
        show_error(app, j->err);
        set_status(app, "model list failed (%s)", prov_get(j->id)->label);
    } else if (j->names && *j->names) {
        guint cnt = g_list_model_get_n_items(G_LIST_MODEL(app->model_list));
        guint sel = GTK_INVALID_LIST_POSITION, k = 0;
        char *keep = g_strdup(current_model(app));
        char **n;

        /* refill without touching the model the user typed; re-select
         * it if it is in the list, fill the entry only when it is empty */
        app->quiet = TRUE;
        g_ptr_array_set_size(app->models, 0);
        if (cnt)
            gtk_string_list_splice(app->model_list, 0, cnt, NULL);
        for (n = j->names; *n; n++, k++) {
            g_ptr_array_add(app->models, g_strdup(*n));
            gtk_string_list_append(app->model_list, *n);
            if (!strcmp(*n, keep))
                sel = k;
        }
        app->quiet = FALSE;
        if (sel != GTK_INVALID_LIST_POSITION) {
            gtk_drop_down_set_selected(GTK_DROP_DOWN(app->model_dd), sel);
        } else if (!*keep) {
            gtk_drop_down_set_selected(GTK_DROP_DOWN(app->model_dd), 0);
            gtk_editable_set_text(GTK_EDITABLE(app->model_entry), j->names[0]);
        }
        g_free(keep);
        set_status(app, "%u models loaded (%s)",
                   app->models->len, prov_get(j->id)->label);
    } else {
        set_status(app, "no models returned");
    }
    g_strfreev(j->names);
    g_strfreev(j->headers);
    g_free(j->url);
    g_free(j->err);
    g_free(j);
    return G_SOURCE_REMOVE;
}

static gpointer models_thread(gpointer data)
{
    ModelsJob *j = data;
    GString *body = g_string_new(NULL);
    CURL *c = curl_easy_init();
    struct curl_slist *h = NULL;
    char **hh;
    long code = 0;
    CURLcode rc;

    if (!c) {
        j->err = g_strdup("curl init failed");
        goto out;
    }
    for (hh = j->headers; hh && *hh; hh++)
        h = curl_slist_append(h, *hh);
    curl_easy_setopt(c, CURLOPT_URL, j->url);
    if (h)
        curl_easy_setopt(c, CURLOPT_HTTPHEADER, h);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, models_write_cb);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, body);
    curl_easy_setopt(c, CURLOPT_XFERINFOFUNCTION, models_progress);
    curl_easy_setopt(c, CURLOPT_XFERINFODATA, j);
    curl_easy_setopt(c, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 15L);
    curl_easy_setopt(c, CURLOPT_TIMEOUT, 30L);
    rc = curl_easy_perform(c);
    curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
    if (rc != CURLE_OK)
        j->err = g_strdup_printf("network error: %s", curl_easy_strerror(rc));
    else if (code == 200)
        j->names = prov_parse_models(j->id, body->str, body->len);
    else if (!(j->err = body_error(body->str, body->len))) {
        char *msg = utf8_clip(body->str, 200);

        j->err = g_strdup_printf("HTTP %ld: %s", code, msg);
        g_free(msg);
    }
    curl_slist_free_all(h);
    curl_easy_cleanup(c);
out:
    g_string_free(body, TRUE);
    g_idle_add(models_done_idle, j);
    return NULL;
}

/* ================================================================== */
/*  signal handlers                                                   */
/* ================================================================== */

static void on_load_models(GtkButton *b, gpointer data)
{
    App *app = data;
    ProvListReq *r;
    ModelsJob *j;

    (void)b;
    if (app->models_job) {
        set_status(app, "model list is already loading…");
        return;
    }
    r = prov_list_models(app->prov_id,
            gtk_editable_get_text(GTK_EDITABLE(app->host_e)),
            gtk_editable_get_text(GTK_EDITABLE(app->key_e)));
    j = g_new0(ModelsJob, 1);
    j->app = app;
    j->id = app->prov_id;
    j->url = g_strdup(r->url);
    j->headers = r->headers ? g_strdupv(r->headers) : NULL;
    prov_list_req_free(r);
    app->models_job = j;
    set_status(app, "loading model list…");
    j->thread = g_thread_new("prov-models", models_thread, j);
}

static void on_preview(GtkButton *b, gpointer data)
{
    App *app = data;
    char *input = buffer_text(app->input_buf);
    GPtrArray *hist = g_ptr_array_new_with_free_func(msg_unref);
    ProvRequest *r;
    GString *s = g_string_new(NULL);
    char **h;
    guint i;

    (void)b;
    if (!file_dialog_ok(app))
        return;
    sync_system(app);
    for (i = 0; i < app->history->len; i++)
        g_ptr_array_add(hist, preview_copy(g_ptr_array_index(app->history, i)));
    if ((input && *input) || app->att->len) {
        Msg *next = compose_user_msg(app->att, input, FALSE);

        g_ptr_array_add(hist, preview_copy(next));
        msg_unref(next);
    }
    {
        const char *model = current_model(app);
        GenParams gp;

        gen_params(app, model, &gp);
        r = prov_build_request(app->prov_id,
                gtk_editable_get_text(GTK_EDITABLE(app->host_e)), model,
                gtk_editable_get_text(GTK_EDITABLE(app->key_e)),
                gtk_check_button_get_active(GTK_CHECK_BUTTON(app->stream_cb)),
                &gp, hist);
    }
    g_ptr_array_unref(hist);

    g_string_append_printf(s, "POST %s\n", r->url);
    for (h = r->headers; h && *h; h++) {          /* mask secrets */
        const char *colon = strchr(*h, ':');

        if (colon && (g_ascii_strncasecmp(*h, "Authorization:", 14) == 0 ||
                      strstr(*h, "api-key")))
            g_string_append_printf(s, "%.*s: ***\n", (int)(colon - *h), *h);
        else
            g_string_append_printf(s, "%s\n", *h);
    }
    g_string_append_c(s, '\n');
    {
        JsonParser *p = json_parser_new();

        if (json_parser_load_from_data(p, r->body, -1, NULL)) {
            char *pretty = node_to_string(json_parser_get_root(p), TRUE);
            g_string_append(s, pretty);
            g_free(pretty);
        } else {
            g_string_append(s, r->body);
        }
        g_object_unref(p);
    }
    show_text_window(app, "Request preview", s->str);
    g_string_free(s, TRUE);
    g_free(input);
    prov_request_free(r);
}

/* refs on the current entries: cheap, and safe to read from the worker
 * thread because entries are never edited in place */
static GPtrArray *history_snapshot(GPtrArray *hist)
{
    GPtrArray *s = g_ptr_array_new_full(hist->len, msg_unref);
    guint i;

    for (i = 0; i < hist->len; i++)
        g_ptr_array_add(s, msg_ref(g_ptr_array_index(hist, i)));
    return s;
}

/* Hand the current history and settings to a worker thread, which
 * builds the request and runs it. Nothing slow happens here; bubble
 * state (cur_box & co.) is set up by the caller. */
static void start_request(App *app, guint retries)
{
    const char *model = current_model(app);
    gboolean stream = gtk_check_button_get_active(GTK_CHECK_BUTTON(app->stream_cb));
    Worker *wd = worker_new(app, app->prov_id, stream);

    gen_params(app, model, &wd->gp);
    wd->host = g_strdup(gtk_editable_get_text(GTK_EDITABLE(app->host_e)));
    wd->model = g_strdup(model);
    wd->key = g_strdup(app->keys[app->prov_id]);
    wd->hist = history_snapshot(app->history);
    if (!app->curl)
        app->curl = curl_easy_init();
    if (!app->multi)
        app->multi = curl_multi_init();
    wd->curl = app->curl;                  /* the previous thread was joined */
    wd->multi = app->multi;
    wd->qkey = quirk_key(app->prov_id, model);
    wd->quirks = wd->gp.quirks;
    wd->retries = retries;
    wd->t_start = g_get_monotonic_time();
    app->worker = wd;
    app->busy = TRUE;
    g_string_truncate(app->reply_acc, 0);

    gtk_spinner_start(GTK_SPINNER(app->spinner));
    gtk_widget_set_sensitive(app->send_btn, FALSE);
    gtk_widget_set_sensitive(app->stop_btn, TRUE);
    set_status(app, app->continuing ? "continuing…"
               : stream ? "streaming…" : "waiting for reply…");
    wd->thread = g_thread_new("chat", worker_thread, wd);
}

static void on_send(GtkButton *btn, gpointer data)
{
    App *app = data;
    char *input = buffer_text(app->input_buf);
    const char *model = current_model(app);

    (void)btn;
    if (app->busy || !input || (!*input && app->att->len == 0)) {
        g_free(input);
        return;
    }
    if (!model || !*model) {
        show_error(app, "Pick or type a model name first.");
        g_free(input);
        return;
    }
    if (app->attach_job) {                 /* they would miss this turn */
        set_status(app, "still reading the attachments — send again when "
                        "they are listed");
        g_free(input);
        return;
    }

    /* remember host/key for this provider (in-memory, maybe on disk) */
    g_free(app->hosts[app->prov_id]);
    app->hosts[app->prov_id] =
        g_strdup(gtk_editable_get_text(GTK_EDITABLE(app->host_e)));
    g_free(app->keys[app->prov_id]);
    app->keys[app->prov_id] =
        g_strdup(gtk_editable_get_text(GTK_EDITABLE(app->key_e)));

    sync_system(app);

    /* transcript + canonical history */
    chat_add_user(app, input, app->att);
    g_ptr_array_add(app->history, compose_user_msg(app->att, input, TRUE));
    g_ptr_array_set_size(app->att, 0);     /* attachments go with this turn */
    att_refresh(app);
    gtk_text_buffer_set_text(app->input_buf, "", -1);
    g_free(input);

    /* Both bubbles are up before the main loop runs again. Nothing below
     * blocks: the request is assembled on the worker thread and the
     * config write (an fsync) is left to the debounce timer. */
    app->cont_count = 0;
    app->net_retries = 0;
    app->tool_rounds = 0;
    app->continuing = FALSE;
    app->ctx_warned = FALSE;
    app->t_turn = g_get_monotonic_time();
    asst_begin(app);
    asst_wait_begin(app);
    config_save_later(app);
    start_request(app, 0);
}

static void on_stop(GtkButton *b, gpointer data)
{
    App *app = data;

    (void)b;
    if (app->worker) {
        g_atomic_int_set(&app->worker->cancel, 1);
        set_status(app, "stopping…");
    }
    if (app->search_job) {                 /* a search between two turns */
        g_atomic_int_set(&app->search_job->cancel, 1);
        set_status(app, "stopping…");
    }
}

static gboolean on_input_key(GtkEventControllerKey *c, guint keyval,
                             guint keycode, GdkModifierType state, gpointer data)
{
    (void)c;
    (void)keycode;
    if ((state & GDK_CONTROL_MASK) &&
        (keyval == GDK_KEY_Return || keyval == GDK_KEY_KP_Enter)) {
        on_send(NULL, data);
        return TRUE;
    }
    return FALSE;
}

static void on_new_chat(GtkButton *b, gpointer data)
{
    App *app = data;

    (void)b;
    if (app->busy)
        return;
    g_ptr_array_set_size(app->history, 0);
    chat_clear(app);
    gtk_widget_set_sensitive(app->code_btn, FALSE);
    g_string_truncate(app->reply_acc, 0);
    app->cont_count = 0;
    app->net_retries = 0;
    app->tool_rounds = 0;
    app->continuing = FALSE;
    chat_set_name(app, NULL);
    set_status(app, "new conversation");
}

static void on_prov_selected(GObject *o, GParamSpec *ps, gpointer data)
{
    (void)o;
    (void)ps;
    provider_apply((App *)data);
}

/* an API key or host typed in one tab is the same in the others (the
 * settings per provider are shared; the provider and model are not) */
static void share_slot(App *app, gboolean host)
{
    Win *w = app->w;
    ProvId p = app->prov_id;
    const char *v = host ? app->hosts[p] : app->keys[p];
    guint i;

    if (!w)
        return;
    for (i = 0; i < w->apps->len; i++) {
        App *o = g_ptr_array_index(w->apps, i);
        char **slot = host ? &o->hosts[p] : &o->keys[p];
        gboolean q;

        if (o == app || !g_strcmp0(*slot, v))
            continue;
        g_free(*slot);
        *slot = g_strdup(v);
        if (o->prov_id != p)
            continue;
        q = o->quiet;
        o->quiet = TRUE;
        gtk_editable_set_text(GTK_EDITABLE(host ? o->host_e : o->key_e), v ? v : "");
        o->quiet = q;
        if (!host)
            web_refresh(o);
    }
}

static void on_key_changed(GtkEditable *e, gpointer data)
{
    App *app = data;

    if (app->quiet)                        /* provider_apply is refilling */
        return;
    g_free(app->keys[app->prov_id]);
    app->keys[app->prov_id] = g_strdup(gtk_editable_get_text(e));
    share_slot(app, FALSE);
    web_refresh(app);                      /* Ollama search needs this key */
    if (gtk_check_button_get_active(GTK_CHECK_BUTTON(app->remember_cb)))
        config_save_later(app);
}

static void on_web_toggled(GtkCheckButton *cb, gpointer data)
{
    App *app = data;

    (void)cb;
    web_refresh(app);
    config_save_later(app);
}

/* "Check": probe what web search can actually do here */
static void on_web_check(GtkButton *b, gpointer data)
{
    App *app = data;
    ProbeJob *j;

    (void)b;
    if (app->probe_job)
        return;
    j = g_new0(ProbeJob, 1);
    j->app = app;
    j->id = app->prov_id;
    j->model = g_strdup(current_model(app));
    j->host = g_strdup(gtk_editable_get_text(GTK_EDITABLE(app->host_e)));
    j->key = g_strdup(gtk_editable_get_text(GTK_EDITABLE(app->key_e)));
    app->probe_job = j;
    gtk_widget_set_sensitive(app->web_check_btn, FALSE);
    set_status(app, "checking web search…");
    j->thread = g_thread_new("web-probe", probe_thread, j);
}

static void on_host_changed(GtkEditable *e, gpointer data)
{
    App *app = data;

    if (app->quiet)                        /* provider_apply is refilling */
        return;
    g_free(app->hosts[app->prov_id]);
    app->hosts[app->prov_id] = g_strdup(gtk_editable_get_text(e));
    share_slot(app, TRUE);
    if (gtk_check_button_get_active(GTK_CHECK_BUTTON(app->remember_cb)))
        config_save_later(app);
}

static void on_remember_toggled(GtkCheckButton *cb, gpointer data)
{
    App *app = data;
    gboolean on = gtk_check_button_get_active(cb);
    guint i;

    if (app->quiet)
        return;
    for (i = 0; app->w && i < app->w->apps->len; i++) {   /* one setting */
        App *o = g_ptr_array_index(app->w->apps, i);
        gboolean q;

        if (o == app)
            continue;
        q = o->quiet;
        o->quiet = TRUE;
        gtk_check_button_set_active(GTK_CHECK_BUTTON(o->remember_cb), on);
        o->quiet = q;
    }
    config_save(app);
}

static void on_model_changed(GtkEditable *e, gpointer data)
{
    App *app = data;

    (void)e;
    quirks_refresh(app);
    web_refresh(app);                 /* OpenAI: only search models can */
    tab_refresh(app);
}

static void on_quirk_reset(GtkButton *b, gpointer data)
{
    App *app = data;
    char *k = quirk_key(app->prov_id, current_model(app));

    (void)b;
    g_hash_table_remove(app->quirks, k);
    g_hash_table_remove(app->caps, k);
    g_free(k);
    quirks_refresh(app);
    web_refresh(app);
    config_save(app);
    set_status(app, "learned parameter limits cleared for this model");
}

static void on_model_selected(GObject *o, GParamSpec *ps, gpointer data)
{
    App *app = data;
    guint i = gtk_drop_down_get_selected(GTK_DROP_DOWN(app->model_dd));

    (void)o;
    (void)ps;
    if (app->quiet || i == GTK_INVALID_LIST_POSITION || i >= app->models->len)
        return;
    gtk_editable_set_text(GTK_EDITABLE(app->model_entry),
                          g_ptr_array_index(app->models, i));
}

static void on_model_activate(GtkEntry *e, gpointer data)
{
    App *app = data;
    const char *t = gtk_editable_get_text(GTK_EDITABLE(e));
    guint i;

    if (!t || !*t)
        return;
    for (i = 0; i < app->models->len; i++)
        if (!strcmp(g_ptr_array_index(app->models, i), t)) {
            gtk_drop_down_set_selected(GTK_DROP_DOWN(app->model_dd), i);
            return;
        }
    g_ptr_array_add(app->models, g_strdup(t));
    gtk_string_list_append(app->model_list, t);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(app->model_dd),
                               (guint)app->models->len - 1);
}

/* ================================================================== */
/*  UI construction                                                   */
/* ================================================================== */

/* The settings, on two tabs: what to talk to (`conn`: provider, key,
 * host, model, system prompt) and how (`params`: sampling, thinking,
 * context, rendering, web search). */
static void build_settings_pane(App *app, GtkWidget *conn, GtkWidget *params)
{
    GtkWidget *f, *grid, *w, *hbox, *sw, *inner;
    GtkStringList *provs;
    int i;

    /* ---- provider pad ---- */
    f = gtk_frame_new("Provider / API key");
    grid = gtk_grid_new();
    gtk_grid_set_row_spacing(GTK_GRID(grid), 6);
    gtk_grid_set_column_spacing(GTK_GRID(grid), 8);
    margins(grid, 8);
    gtk_frame_set_child(GTK_FRAME(f), grid);

    provs = gtk_string_list_new(NULL);
    for (i = 0; i < PROV_COUNT; i++)
        gtk_string_list_append(provs, prov_get((ProvId)i)->label);
    /* gtk_drop_down_new() consumes the model reference (transfer full);
     * unreffing it here as well freed the list under the drop-down and
     * crashed when the window was closed */
    app->prov_dd = gtk_drop_down_new(G_LIST_MODEL(provs), NULL);

    app->key_e = gtk_password_entry_new();
    gtk_password_entry_set_show_peek_icon(GTK_PASSWORD_ENTRY(app->key_e), TRUE);
    app->host_e = gtk_entry_new();
    gtk_entry_set_placeholder_text(GTK_ENTRY(app->host_e), "https://…");

    w = gtk_label_new("Provider");
    gtk_widget_set_halign(w, GTK_ALIGN_START);
    gtk_grid_attach(GTK_GRID(grid), w, 0, 0, 1, 1);
    gtk_widget_set_hexpand(app->prov_dd, TRUE);
    gtk_grid_attach(GTK_GRID(grid), app->prov_dd, 1, 0, 1, 1);

    w = gtk_label_new("API key");
    gtk_widget_set_halign(w, GTK_ALIGN_START);
    gtk_grid_attach(GTK_GRID(grid), w, 0, 1, 1, 1);
    gtk_widget_set_hexpand(app->key_e, TRUE);
    gtk_grid_attach(GTK_GRID(grid), app->key_e, 1, 1, 1, 1);

    w = gtk_label_new("Host");
    gtk_widget_set_halign(w, GTK_ALIGN_START);
    gtk_grid_attach(GTK_GRID(grid), w, 0, 2, 1, 1);
    gtk_widget_set_hexpand(app->host_e, TRUE);
    gtk_grid_attach(GTK_GRID(grid), app->host_e, 1, 2, 1, 1);

    hbox = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    {
        GtkWidget *load = gtk_button_new_with_label("Load models");
        GtkWidget *prev = gtk_button_new_with_label("Preview request");

        gtk_box_append(GTK_BOX(hbox), load);
        gtk_box_append(GTK_BOX(hbox), prev);
        g_signal_connect(load, "clicked", G_CALLBACK(on_load_models), app);
        g_signal_connect(prev, "clicked", G_CALLBACK(on_preview), app);
    }
    gtk_grid_attach(GTK_GRID(grid), hbox, 1, 3, 1, 1);

    app->remember_cb = gtk_check_button_new_with_label(
            "Remember keys on disk (chmod 600)");
    gtk_grid_attach(GTK_GRID(grid), app->remember_cb, 0, 4, 2, 1);
    gtk_box_append(GTK_BOX(conn), f);

    /* ---- model ---- */
    f = gtk_frame_new("Model");
    grid = gtk_grid_new();
    gtk_grid_set_row_spacing(GTK_GRID(grid), 6);
    gtk_grid_set_column_spacing(GTK_GRID(grid), 8);
    margins(grid, 8);
    gtk_frame_set_child(GTK_FRAME(f), grid);

    app->model_entry = gtk_entry_new();
    gtk_entry_set_placeholder_text(GTK_ENTRY(app->model_entry),
        "llama3.1 · gpt-4o-mini · claude-sonnet-4-5 · gemini-2.5-flash");
    gtk_widget_set_hexpand(app->model_entry, TRUE);
    gtk_grid_attach(GTK_GRID(grid), app->model_entry, 0, 0, 1, 1);

    app->model_list = gtk_string_list_new(NULL);
    app->model_dd = gtk_drop_down_new(G_LIST_MODEL(app->model_list), NULL);
    gtk_widget_set_hexpand(app->model_dd, TRUE);
    gtk_grid_attach(GTK_GRID(grid), app->model_dd, 0, 1, 1, 1);
    gtk_box_append(GTK_BOX(conn), f);

    /* ---- system prompt ---- */
    f = gtk_frame_new("System prompt");
    app->sys_buf = gtk_text_buffer_new(NULL);
    w = gtk_text_view_new_with_buffer(app->sys_buf);
    gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(w), GTK_WRAP_WORD);
    sw = gtk_scrolled_window_new();
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(sw),
                                    GTK_POLICY_AUTOMATIC, GTK_POLICY_AUTOMATIC);
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(sw), w);
    gtk_widget_set_size_request(sw, -1, 90);
    gtk_widget_set_vexpand(sw, TRUE);      /* the rest of the tab's height */
    inner = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    margins(inner, 8);
    gtk_box_append(GTK_BOX(inner), sw);
    gtk_frame_set_child(GTK_FRAME(f), inner);
    gtk_widget_set_vexpand(f, TRUE);
    gtk_box_append(GTK_BOX(conn), f);

    /* ---- parameters ---- */
    f = gtk_frame_new("Parameters");
    grid = gtk_grid_new();
    gtk_grid_set_row_spacing(GTK_GRID(grid), 6);
    gtk_grid_set_column_spacing(GTK_GRID(grid), 8);
    margins(grid, 8);
    gtk_frame_set_child(GTK_FRAME(f), grid);
    {
        struct {
            const char *lbl, *tip;
            GtkWidget **cb, **e;
            const char *dflt;
        } rows[] = {
            { "Temperature", "Sampling temperature. Unchecked: not sent.",
              &app->temp_cb, &app->temp_e, "0.8" },
            { "Top-p", "Nucleus sampling. Unchecked: not sent. Anthropic gets "
              "temperature or top-p, never both.",
              &app->topp_cb, &app->topp_e, "0.9" },
            { "Max tokens", "Unchecked (recommended): OpenAI, Gemini and "
              "Ollama run to the model maximum; Anthropic requires a value "
              "and gets 32000 (64000 with thinking on). Values above a "
              "model's limit are learned and clamped automatically.",
              &app->maxtok_cb, &app->maxtok_e, "16384" },
            { "Seed", "Fixed seed for repeatable sampling. Not sent to "
              "Anthropic, which has no seed.",
              &app->seed_cb, &app->seed_e, "42" },
        };
        static const char *const think_opts[] = {
            "Model default (not sent)", "On", "Off", NULL
        };
        static const char *const effort_opts[] = {
            "Model default (not sent)", "low", "medium", "high", "xhigh", "max",
            NULL
        };
        int r;

        for (r = 0; r < 4; r++) {
            *rows[r].cb = gtk_check_button_new_with_label(rows[r].lbl);
            gtk_widget_set_tooltip_text(*rows[r].cb, rows[r].tip);
            gtk_grid_attach(GTK_GRID(grid), *rows[r].cb, 0, r, 1, 1);
            *rows[r].e = gtk_entry_new();
            gtk_editable_set_text(GTK_EDITABLE(*rows[r].e), rows[r].dflt);
            gtk_widget_set_hexpand(*rows[r].e, TRUE);
            gtk_grid_attach(GTK_GRID(grid), *rows[r].e, 1, r, 1, 1);
            g_object_bind_property(*rows[r].cb, "active", *rows[r].e,
                                   "sensitive", G_BINDING_SYNC_CREATE);
        }
        gtk_check_button_set_active(GTK_CHECK_BUTTON(app->temp_cb), TRUE);

        w = gtk_label_new("Thinking");
        gtk_widget_set_halign(w, GTK_ALIGN_START);
        gtk_grid_attach(GTK_GRID(grid), w, 0, 4, 1, 1);
        app->think_dd = gtk_drop_down_new_from_strings(think_opts);
        gtk_widget_set_tooltip_text(app->think_dd,
            "Off is never sent to models whose thinking cannot be disabled "
            "(Claude Fable / Mythos).");
        gtk_grid_attach(GTK_GRID(grid), app->think_dd, 1, 4, 1, 1);

        w = gtk_label_new("Effort");
        gtk_widget_set_halign(w, GTK_ALIGN_START);
        gtk_grid_attach(GTK_GRID(grid), w, 0, 5, 1, 1);
        app->effort_dd = gtk_drop_down_new_from_strings(effort_opts);
        gtk_widget_set_tooltip_text(app->effort_dd,
            "Anthropic: output_config.effort. OpenAI: reasoning_effort "
            "(xhigh/max sent as high). Not used for Gemini or Ollama.");
        gtk_grid_attach(GTK_GRID(grid), app->effort_dd, 1, 5, 1, 1);

        w = gtk_label_new("Keep loaded");
        gtk_widget_set_halign(w, GTK_ALIGN_START);
        gtk_grid_attach(GTK_GRID(grid), w, 0, 6, 1, 1);
        app->keep_e = gtk_entry_new();
        gtk_editable_set_text(GTK_EDITABLE(app->keep_e), "30m");
        gtk_entry_set_placeholder_text(GTK_ENTRY(app->keep_e),
                                       "server default (5m)");
        gtk_widget_set_tooltip_text(app->keep_e,
            "Ollama only (keep_alive): how long the model stays in memory "
            "after a reply — 30m, 2h, -1 = until Ollama stops, 0 = unload "
            "at once. Empty: server default (5 minutes). A model that is "
            "still loaded answers without the reload pause.");
        gtk_grid_attach(GTK_GRID(grid), app->keep_e, 1, 6, 1, 1);

        w = gtk_label_new("Context");
        gtk_widget_set_halign(w, GTK_ALIGN_START);
        gtk_grid_attach(GTK_GRID(grid), w, 0, 7, 1, 1);
        app->ctx_e = gtk_entry_new();
        gtk_editable_set_text(GTK_EDITABLE(app->ctx_e), "auto");
        gtk_entry_set_placeholder_text(GTK_ENTRY(app->ctx_e),
                                       "server default (4096)");
        gtk_widget_set_tooltip_text(app->ctx_e,
            "Ollama only (num_ctx): how many tokens the model can see at "
            "once. Ollama's own default is 4096 on machines with less than "
            "24 GiB of VRAM, and it silently cuts a longer prompt from the "
            "front — a 40-page PDF is about 30 000 tokens.\n\n"
            "auto: sized to the conversation (steps of 8192, room for the "
            "reply), up to what the model was trained for; it only grows, "
            "since every change reloads the model. A number (32768, 32k) "
            "fixes it. Empty: Ollama's default.\n\nA larger context needs "
            "more memory; ollama ps shows whether the model still fits on "
            "the GPU.");
        gtk_grid_attach(GTK_GRID(grid), app->ctx_e, 1, 7, 1, 1);

        app->adapt_cb = gtk_check_button_new_with_label(
            "Auto-adapt: drop parameters the API rejects, then retry");
        gtk_check_button_set_active(GTK_CHECK_BUTTON(app->adapt_cb), TRUE);
        gtk_grid_attach(GTK_GRID(grid), app->adapt_cb, 0, 8, 2, 1);

        app->cont_cb = gtk_check_button_new_with_label(
            "Auto-continue a reply cut off by the token limit");
        gtk_widget_set_tooltip_text(app->cont_cb,
            "When a reply stops because of the output-token limit, send "
            "\"continue\" and append the result to the same reply "
            "(up to 8 times per turn).");
        gtk_check_button_set_active(GTK_CHECK_BUTTON(app->cont_cb), TRUE);
        gtk_grid_attach(GTK_GRID(grid), app->cont_cb, 0, 9, 2, 1);

        app->math_cb = gtk_check_button_new_with_label(
            "Render LaTeX math in replies");
        {
            char *tex = g_find_program_in_path("pdflatex");
            char *tip = g_strdup_printf(
                "$…$, $$…$$, \\(…\\), \\[…\\] and equation/align/gather… "
                "outside code are typeset with pdflatex and shown as "
                "formulas. Copying a selection gives the LaTeX back; saved "
                "chats keep it too.\n\npdflatex: %s",
                tex ? tex : "not found — sudo apt install texlive-latex-base "
                            "texlive-latex-recommended");

            gtk_widget_set_tooltip_text(app->math_cb, tip);
            g_free(tip);
            g_free(tex);
        }
        gtk_check_button_set_active(GTK_CHECK_BUTTON(app->math_cb), TRUE);
        gtk_grid_attach(GTK_GRID(grid), app->math_cb, 0, 10, 2, 1);

        app->md_cb = gtk_check_button_new_with_label(
            "Render Markdown in replies");
        gtk_widget_set_tooltip_text(app->md_cb,
            "Headings, bold/italic/strike, `code` and code blocks, lists and "
            "task lists, quotes, rules, links (click to open) and tables are "
            "shown formatted as each line arrives. The markup is only hidden: "
            "copying a selection gives the Markdown back, and saved chats "
            "keep it.");
        gtk_check_button_set_active(GTK_CHECK_BUTTON(app->md_cb), TRUE);
        gtk_grid_attach(GTK_GRID(grid), app->md_cb, 0, 11, 2, 1);

        /* ---- web search ---- */
        hbox = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
        app->web_cb = gtk_check_button_new_with_label(
            "Web search: let the model look things up");
        gtk_widget_set_tooltip_text(app->web_cb,
            "Each provider's own mechanism. Gemini gets the google_search "
            "tool, Anthropic its web_search server tool and OpenAI "
            "web_search_options — those three search inside the request "
            "and cite what they used. Ollama runs no tools itself: this "
            "client performs web_search / web_fetch against ollama.com "
            "with the key from the provider pad and asks the model again "
            "(up to 4 rounds), and raises num_ctx to 32768 for those "
            "turns because results are long. Searching sends your query "
            "to a search service, and the hosted providers bill it.");
        gtk_widget_set_hexpand(app->web_cb, TRUE);
        app->web_check_btn = gtk_button_new_with_label("Check");
        gtk_widget_set_tooltip_text(app->web_check_btn,
            "Ollama only: ask the server whether this model takes tool "
            "calls, and ollama.com whether the key works.");
        gtk_widget_set_valign(app->web_check_btn, GTK_ALIGN_CENTER);
        gtk_box_append(GTK_BOX(hbox), app->web_cb);
        gtk_box_append(GTK_BOX(hbox), app->web_check_btn);
        gtk_grid_attach(GTK_GRID(grid), hbox, 0, 12, 2, 1);

        app->web_label = gtk_label_new(NULL);
        gtk_label_set_wrap(GTK_LABEL(app->web_label), TRUE);
        gtk_label_set_xalign(GTK_LABEL(app->web_label), 0.0f);
        gtk_widget_add_css_class(app->web_label, "note");
        gtk_widget_add_css_class(app->web_label, "dim-label");
        gtk_widget_set_visible(app->web_label, FALSE);
        gtk_grid_attach(GTK_GRID(grid), app->web_label, 0, 13, 2, 1);

        hbox = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
        app->quirk_label = gtk_label_new(NULL);
        gtk_label_set_wrap(GTK_LABEL(app->quirk_label), TRUE);
        gtk_label_set_xalign(GTK_LABEL(app->quirk_label), 0.0f);
        gtk_widget_add_css_class(app->quirk_label, "dim-label");
        gtk_widget_add_css_class(app->quirk_label, "note");
        gtk_widget_set_hexpand(app->quirk_label, TRUE);
        app->quirk_reset = gtk_button_new_with_label("Reset");
        gtk_widget_set_tooltip_text(app->quirk_reset,
            "Forget what was learned for this model");
        gtk_widget_set_valign(app->quirk_reset, GTK_ALIGN_CENTER);
        gtk_box_append(GTK_BOX(hbox), app->quirk_label);
        gtk_box_append(GTK_BOX(hbox), app->quirk_reset);
        gtk_widget_set_visible(app->quirk_label, FALSE);
        gtk_widget_set_visible(app->quirk_reset, FALSE);
        gtk_grid_attach(GTK_GRID(grid), hbox, 0, 14, 2, 1);
    }
    app->stream_cb = gtk_check_button_new_with_label("Stream");
    gtk_check_button_set_active(GTK_CHECK_BUTTON(app->stream_cb), TRUE);
    gtk_grid_attach(GTK_GRID(grid), app->stream_cb, 0, 15, 2, 1);
    gtk_box_append(GTK_BOX(params), f);

    /* pad signal wiring */
    g_signal_connect(app->prov_dd, "notify::selected",
                     G_CALLBACK(on_prov_selected), app);
    g_signal_connect(app->key_e, "changed", G_CALLBACK(on_key_changed), app);
    g_signal_connect(app->host_e, "changed", G_CALLBACK(on_host_changed), app);
    g_signal_connect(app->remember_cb, "toggled",
                     G_CALLBACK(on_remember_toggled), app);
    g_signal_connect(app->model_dd, "notify::selected",
                     G_CALLBACK(on_model_selected), app);
    g_signal_connect(app->model_entry, "activate",
                     G_CALLBACK(on_model_activate), app);
    g_signal_connect(app->model_entry, "changed",
                     G_CALLBACK(on_model_changed), app);
    g_signal_connect(app->quirk_reset, "clicked",
                     G_CALLBACK(on_quirk_reset), app);
    g_signal_connect(app->web_cb, "toggled",
                     G_CALLBACK(on_web_toggled), app);
    g_signal_connect_swapped(app->math_cb, "toggled",
                             G_CALLBACK(config_save_later), app);
    g_signal_connect_swapped(app->md_cb, "toggled",
                             G_CALLBACK(config_save_later), app);
    g_signal_connect(app->web_check_btn, "clicked",
                     G_CALLBACK(on_web_check), app);
}

static void build_chat_pane(App *app, GtkWidget *right)
{
    GtkWidget *sw, *cbox, *row, *arow, *scroll_in, *sep, *frame;
    GtkEventController *key, *motion;
    GtkGesture *click;

    /* ---- transcript ---- */
    app->chat_box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_widget_add_css_class(app->chat_box, "chat");

    sw = gtk_scrolled_window_new();
    app->chat_sw = sw;
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(sw),
                                    GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    gtk_scrolled_window_set_has_frame(GTK_SCROLLED_WINDOW(sw), TRUE);
    gtk_widget_add_css_class(sw, "chat-window");
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(sw), app->chat_box);
    gtk_widget_set_vexpand(sw, TRUE);
    gtk_box_append(GTK_BOX(right), sw);
    app->chat_adj = gtk_scrolled_window_get_vadjustment(GTK_SCROLLED_WINDOW(sw));
    app->follow = TRUE;
    g_signal_connect(app->chat_adj, "value-changed",
                     G_CALLBACK(on_adj_value), app);
    g_signal_connect(app->chat_adj, "notify::upper",
                     G_CALLBACK(on_adj_bounds), app);
    g_signal_connect(app->chat_adj, "notify::page-size",
                     G_CALLBACK(on_adj_bounds), app);

    /* Capture mouse motion and button release on the scrolled window so
     * dragging a text selection to the top/bottom edge scrolls the chat. */
    motion = gtk_event_controller_motion_new();
    gtk_event_controller_set_propagation_phase(motion, GTK_PHASE_CAPTURE);
    g_signal_connect(motion, "motion", G_CALLBACK(on_chat_motion), app);
    gtk_widget_add_controller(sw, motion);

    click = gtk_gesture_click_new();
    gtk_event_controller_set_propagation_phase(GTK_EVENT_CONTROLLER(click),
                                               GTK_PHASE_CAPTURE);
    g_signal_connect(click, "released", G_CALLBACK(on_chat_btn_released), app);
    g_signal_connect_swapped(click, "stopped",
                             G_CALLBACK(drag_scroll_stop), app);
    gtk_widget_add_controller(sw, GTK_EVENT_CONTROLLER(click));

    /* ---- a visible break, then the composer in its own frame ---- */
    sep = gtk_separator_new(GTK_ORIENTATION_HORIZONTAL);
    gtk_widget_set_margin_top(sep, 6);
    gtk_widget_set_margin_bottom(sep, 2);
    gtk_box_append(GTK_BOX(right), sep);

    frame = gtk_frame_new("Your message  ·  Ctrl+Enter sends");
    gtk_widget_add_css_class(frame, "composer");
    cbox = gtk_box_new(GTK_ORIENTATION_VERTICAL, 6);
    margins(cbox, 8);
    gtk_frame_set_child(GTK_FRAME(frame), cbox);

    app->input_buf = gtk_text_buffer_new(NULL);
    {
        GtkWidget *iv = gtk_text_view_new_with_buffer(app->input_buf);

        app->input_view = iv;

        gtk_text_view_set_wrap_mode(GTK_TEXT_VIEW(iv), GTK_WRAP_WORD);
        key = gtk_event_controller_key_new();
        g_signal_connect(key, "key-pressed", G_CALLBACK(on_input_key), app);
        gtk_widget_add_controller(iv, key);
        scroll_in = gtk_scrolled_window_new();
        gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(scroll_in),
                                        GTK_POLICY_AUTOMATIC,
                                        GTK_POLICY_AUTOMATIC);
        gtk_scrolled_window_set_has_frame(GTK_SCROLLED_WINDOW(scroll_in), TRUE);
        gtk_widget_add_css_class(scroll_in, "composer-input");
        gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(scroll_in), iv);
        gtk_widget_set_size_request(scroll_in, -1, 110);
    }

    row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    app->send_btn = gtk_button_new_with_label("Send");
    gtk_widget_add_css_class(app->send_btn, "suggested-action");
    app->stop_btn = gtk_button_new_with_label("Stop");
    gtk_widget_set_sensitive(app->stop_btn, FALSE);
    app->spinner = gtk_spinner_new();
    app->status = gtk_label_new("ready");
    gtk_label_set_ellipsize(GTK_LABEL(app->status), PANGO_ELLIPSIZE_END);
    gtk_widget_set_halign(app->status, GTK_ALIGN_START);
    gtk_widget_set_hexpand(app->status, TRUE);
    g_signal_connect(app->send_btn, "clicked", G_CALLBACK(on_send), app);
    g_signal_connect(app->stop_btn, "clicked", G_CALLBACK(on_stop), app);

    gtk_box_append(GTK_BOX(row), app->send_btn);
    gtk_box_append(GTK_BOX(row), app->stop_btn);
    gtk_box_append(GTK_BOX(row), app->spinner);
    gtk_box_append(GTK_BOX(row), app->status);
    {
        GtkWidget *save_btn = gtk_button_new_with_label("Save chat…");

        /* with the chat, not on a settings tab that may be hidden */
        app->newchat_btn = gtk_button_new_with_label("New chat");
        g_signal_connect(app->newchat_btn, "clicked",
                         G_CALLBACK(on_new_chat), app);
        gtk_box_append(GTK_BOX(row), app->newchat_btn);

        app->code_btn = gtk_button_new_with_label("Save code…");
        gtk_widget_set_sensitive(app->code_btn, FALSE);
        g_signal_connect(save_btn, "clicked", G_CALLBACK(on_save_chat), app);
        g_signal_connect(app->code_btn, "clicked",
                         G_CALLBACK(on_save_code), app);
        gtk_box_append(GTK_BOX(row), save_btn);
        gtk_box_append(GTK_BOX(row), app->code_btn);
    }

    /* attachment strip between the composer and the send row */
    arow = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    {
        GtkWidget *attach_btn = gtk_button_new_with_label("Attach…");

        app->attach_btn = attach_btn;
        gtk_widget_set_tooltip_text(attach_btn,
            "Images, text files and documents. PDF, DOCX, PPTX, XLSX, "
            "ODT/ODS/ODP and EPUB are read here; .doc, .rtf, .ppt, .xls and "
            "others go through antiword/catdoc or LibreOffice. A scanned "
            "PDF is sent as page images.");
        app->att_clear_btn = gtk_button_new_with_label("Clear");
        app->att_label = gtk_label_new("no attachments");
        gtk_label_set_ellipsize(GTK_LABEL(app->att_label), PANGO_ELLIPSIZE_END);
        gtk_widget_set_halign(app->att_label, GTK_ALIGN_START);
        gtk_widget_set_hexpand(app->att_label, TRUE);
        gtk_widget_add_css_class(app->att_label, "dim-label");
        gtk_widget_set_sensitive(app->att_clear_btn, FALSE);
        g_signal_connect(attach_btn, "clicked", G_CALLBACK(on_attach), app);
        g_signal_connect(app->att_clear_btn, "clicked",
                         G_CALLBACK(on_att_clear), app);
        gtk_box_append(GTK_BOX(arow), attach_btn);
        gtk_box_append(GTK_BOX(arow), app->att_clear_btn);
        gtk_box_append(GTK_BOX(arow), app->att_label);
    }

    gtk_box_append(GTK_BOX(cbox), scroll_in);
    gtk_box_append(GTK_BOX(cbox), arow);
    gtk_box_append(GTK_BOX(cbox), row);
    gtk_box_append(GTK_BOX(right), frame);
}

/* ================================================================== */
/*  application lifecycle                                             */
/* ================================================================== */

/* Save while the widgets still exist. "shutdown" fires only after the
 * window has been destroyed, so config_save() there read freed widgets. */
/* a tab (or the window) is going: stop its timers, cancel its work; the
 * callbacks still to come see app->closing and leave the UI alone */
static void app_close_prepare(App *app)
{
    drag_scroll_stop(app);
    if (app->wait_id) {
        g_source_remove(app->wait_id);
        app->wait_id = 0;
    }
    if (app->save_id) {
        g_source_remove(app->save_id);
        app->save_id = 0;
    }
    if (app->worker)
        g_atomic_int_set(&app->worker->cancel, 1);
    if (app->models_job)
        g_atomic_int_set(&app->models_job->cancel, 1);
    if (app->search_job)
        g_atomic_int_set(&app->search_job->cancel, 1);
    if (app->probe_job)
        g_atomic_int_set(&app->probe_job->cancel, 1);
    g_cancellable_cancel(app->bg_cancel);  /* pdflatex */
    if (app->attach_job)                   /* converters, OCR, reads */
        g_cancellable_cancel(app->attach_job->cancel);
    app->closing = TRUE;
}

/* the main loop is over: let the background threads finish before
 * curl_global_cleanup() runs (their idles never fire; they leak a few
 * bytes, which is fine at exit) */
static void app_shutdown(App *app)
{
    int i;

    if (app->reaped)
        return;
    if (app->worker) {
        g_atomic_int_set(&app->worker->cancel, 1);
        if (app->worker->thread) {
            g_thread_join(app->worker->thread);
            app->worker->thread = NULL;
        }
    }
    if (app->models_job) {
        g_atomic_int_set(&app->models_job->cancel, 1);
        if (app->models_job->thread) {
            g_thread_join(app->models_job->thread);
            app->models_job->thread = NULL;
        }
    }
    if (app->search_job) {
        g_atomic_int_set(&app->search_job->cancel, 1);
        if (app->search_job->thread) {
            g_thread_join(app->search_job->thread);
            app->search_job->thread = NULL;
        }
    }
    if (app->probe_job) {
        g_atomic_int_set(&app->probe_job->cancel, 1);
        if (app->probe_job->thread) {
            g_thread_join(app->probe_job->thread);
            app->probe_job->thread = NULL;
        }
    }
    /* cancelling kills a running pdflatex / LibreOffice, so these joins
     * are short; queued formula batches are dropped */
    g_cancellable_cancel(app->bg_cancel);
    if (app->attach_job)
        g_cancellable_cancel(app->attach_job->cancel);
    if (app->attach_job && app->attach_job->thread) {
        g_thread_join(app->attach_job->thread);
        app->attach_job->thread = NULL;
    }
    if (app->tex_pool) {
        g_thread_pool_free(app->tex_pool, TRUE, TRUE);
        app->tex_pool = NULL;
    }
    if (app->curl) {                       /* no thread is using them now */
        curl_easy_cleanup(app->curl);
        app->curl = NULL;
    }
    if (app->multi) {
        curl_multi_cleanup(app->multi);
        app->multi = NULL;
    }
    for (i = 0; i < PROV_COUNT; i++) {
        g_free(app->keys[i]);
        g_free(app->hosts[i]);
        g_free(app->pmodel[i]);
        app->keys[i] = app->hosts[i] = app->pmodel[i] = NULL;
    }
    app->reaped = TRUE;
}

static App *tab_current(Win *w)
{
    GtkWidget *pg;

    if (!w->notebook)
        return NULL;
    pg = gtk_notebook_get_nth_page(GTK_NOTEBOOK(w->notebook),
             gtk_notebook_get_current_page(GTK_NOTEBOOK(w->notebook)));
    return pg ? g_object_get_data(G_OBJECT(pg), "app") : NULL;
}

static gboolean on_close_request(GtkWindow *win, gpointer data)
{
    Win *w = data;
    App *cur = tab_current(w);
    guint i;

    (void)win;
    if (cur)                               /* the next start begins from it */
        config_save(cur);
    for (i = 0; i < w->apps->len; i++)
        app_close_prepare(g_ptr_array_index(w->apps, i));
    if (w->tick_id) {
        g_source_remove(w->tick_id);
        w->tick_id = 0;
    }
    return FALSE;                          /* let the window close */
}

static void on_shutdown(GApplication *gapp, gpointer data)
{
    Win *w = data;
    guint i;

    (void)gapp;
    for (i = 0; i < w->apps->len; i++)
        app_shutdown(g_ptr_array_index(w->apps, i));
    for (i = 0; i < w->closing->len; i++)
        app_shutdown(g_ptr_array_index(w->closing, i));
}

/* one settings tab: a scrolling column of frames */
static GtkWidget *settings_page(GtkWidget *stack, const char *name,
                                const char *title)
{
    GtkWidget *sw = gtk_scrolled_window_new();
    GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);

    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(sw),
                                   GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    margins(box, 8);
    gtk_widget_set_margin_top(box, 4);
    gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(sw), box);
    gtk_stack_add_titled(GTK_STACK(stack), sw, name, title);
    return box;
}

/* ---- chat tabs ----------------------------------------------------- */

#define TAB_HELP \
    "Ctrl+T opens another chat tab, with its own provider and model; " \
    "Ctrl+PageUp / Ctrl+PageDown switch tabs, Ctrl+W closes one."

/* a tab's label: the chat's name, else its model; the window title follows
 * the tab in front */
static void tab_refresh(App *app)
{
    const char *model;
    char *txt, *tip;

    if (!app->tab_label || app->closing)
        return;
    model = current_model(app);
    txt = app->chat_name ? g_strdup(app->chat_name)
        : (model && *model) ? g_strdup(model)
                            : g_strdup_printf("Chat %u", app->tab_no);
    tip = g_strdup_printf("%s · %s", prov_get(app->prov_id)->label,
                          (model && *model) ? model : "no model yet");
    gtk_label_set_text(GTK_LABEL(app->tab_label), txt);
    /* a notebook gives a tab its minimum: as wide as the name (up to 24) */
    gtk_label_set_width_chars(GTK_LABEL(app->tab_label),
                              (int)MIN(g_utf8_strlen(txt, -1), 24));
    gtk_widget_set_tooltip_text(gtk_widget_get_parent(app->tab_label), tip);
    if (app->w && tab_current(app->w) == app) {
        char *title = app->chat_name
            ? g_strdup_printf("%s — ollama-gui", app->chat_name)
            : (model && *model) ? g_strdup_printf("%s — ollama-gui", model)
                                : g_strdup(APP_TITLE);

        gtk_window_set_title(app->win, title);
        g_free(title);
    }
    g_free(txt);
    g_free(tip);
}

/* the close buttons only while there is more than one tab */
static void tabs_close_buttons(Win *w)
{
    guint i;

    for (i = 0; i < w->apps->len; i++) {
        App *a = g_ptr_array_index(w->apps, i);

        gtk_widget_set_visible(a->tab_close, w->apps->len > 1);
    }
}

/* a dot on the tabs that are working (a reply streaming, files being read) */
static gboolean tabs_tick(gpointer data)
{
    Win *w = data;
    guint i;

    for (i = 0; i < w->apps->len; i++) {
        App *a = g_ptr_array_index(w->apps, i);

        gtk_widget_set_visible(a->tab_busy, a->busy || a->attach_job != NULL);
    }
    return G_SOURCE_CONTINUE;
}

/* a closed tab, once its threads have finished: give back what it holds.
 * The App itself stays (a few hundred bytes): a formula batch's idle may
 * still be queued and looks at app->closing. */
static gboolean app_reap_tick(gpointer data)
{
    App *app = data;

    if (app->worker || app->models_job || app->search_job || app->probe_job ||
        app->attach_job)
        return G_SOURCE_CONTINUE;
    app_shutdown(app);                     /* joins nothing still running */
    g_ptr_array_set_size(app->history, 0);
    g_ptr_array_set_size(app->att, 0);
    g_hash_table_remove_all(app->tex_cache);
    if (app->page) {
        g_object_unref(app->page);         /* the transcript's widgets */
        app->page = NULL;
    }
    g_ptr_array_remove(app->w->closing, app);
    return G_SOURCE_REMOVE;
}

static void tab_close(App *app, gboolean ask);

static void tab_close_answer(GObject *src, GAsyncResult *res, gpointer data)
{
    App *app = data;
    int k = gtk_alert_dialog_choose_finish(GTK_ALERT_DIALOG(src), res, NULL);

    if (k == 1 && !app->closing)
        tab_close(app, FALSE);
}

/* close a chat tab: asked first when it holds a conversation */
static void tab_close(App *app, gboolean ask)
{
    Win *w = app->w;
    GtkNotebook *nb = GTK_NOTEBOOK(w->notebook);
    int n;

    if (app->closing)
        return;
    if (w->apps->len <= 1) {
        set_status(app, "this is the only chat tab");
        return;
    }
    if (ask && (app->history->len > 0 || app->busy)) {
        GtkAlertDialog *d = gtk_alert_dialog_new("Close this chat tab?");
        const char *buttons[] = { "Cancel", "Close", NULL };

        gtk_alert_dialog_set_detail(d, app->busy
            ? "A reply is still coming; it is stopped. The conversation is "
              "lost unless you saved it (Save chat…)."
            : "The conversation is lost unless you saved it (Save chat…).");
        gtk_alert_dialog_set_buttons(d, buttons);
        gtk_alert_dialog_set_cancel_button(d, 0);
        gtk_alert_dialog_set_default_button(d, 1);
        gtk_alert_dialog_choose(d, app->win, NULL, tab_close_answer, app);
        g_object_unref(d);
        return;
    }
    app_close_prepare(app);
    g_ptr_array_remove(w->apps, app);
    g_ptr_array_add(w->closing, app);
    g_object_ref(app->page);               /* late callbacks may still touch it */
    n = gtk_notebook_page_num(nb, app->page);
    if (n >= 0)
        gtk_notebook_remove_page(nb, n);
    g_timeout_add(250, app_reap_tick, app);
    tabs_close_buttons(w);
}

static void on_tab_close_clicked(GtkButton *b, gpointer data)
{
    (void)b;
    tab_close(data, TRUE);
}

static void on_tab_switched(GtkNotebook *nb, GtkWidget *page, guint n,
                            gpointer data)
{
    App *app = g_object_get_data(G_OBJECT(page), "app");

    (void)nb;
    (void)n;
    (void)data;
    if (!app || app->closing)
        return;
    tab_refresh(app);                      /* (after the switch) the title */
    if (app->input_view)
        gtk_widget_grab_focus(app->input_view);
}

/* one chat tab: a whole App, settings and transcript, in the notebook.
 * A new tab starts from `from`'s settings (provider, model, parameters,
 * keys); the learned limits per model are shared by all tabs. */
static App *app_new(Win *w, App *from)
{
    App *app, *first = w->apps->len ? g_ptr_array_index(w->apps, 0) : NULL;
    GtkWidget *paned, *left, *right, *switcher, *conn, *params, *tab, *x;
    GtkNotebook *nb = GTK_NOTEBOOK(w->notebook);
    int i, n;

    if (from)                              /* the file then holds its settings */
        config_save(from);
    app = g_new0(App, 1);
    app->w = w;
    app->win = w->win;
    app->tab_no = ++w->serial;
    app->history = g_ptr_array_new_with_free_func(msg_unref);
    app->models = g_ptr_array_new_with_free_func(g_free);
    app->reply_acc = g_string_new(NULL);
    app->att = g_ptr_array_new_with_free_func(attachment_free);
    app->quirks = first ? g_hash_table_ref(first->quirks)
                        : g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);
    app->caps = first ? g_hash_table_ref(first->caps)
                      : g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);
    app->ctx_max = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);
    app->ctx_used = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);
    app->bg_cancel = g_cancellable_new();
    app->tex_cache = g_hash_table_new_full(g_str_hash, g_str_equal, g_free,
                                           tex_image_free);
    app->tex_pool = g_thread_pool_new(math_job_run, NULL, 1, FALSE, NULL);
    {
        char *tex = g_find_program_in_path("pdflatex");

        app->tex_ok = tex != NULL;
        g_free(tex);
    }
    config_load(app);
    if (from) {                 /* keys not remembered on disk, too */
        for (i = 0; i < PROV_COUNT; i++) {
            if (from->keys[i]) {
                g_free(app->keys[i]);
                app->keys[i] = g_strdup(from->keys[i]);
            }
            if (from->hosts[i]) {
                g_free(app->hosts[i]);
                app->hosts[i] = g_strdup(from->hosts[i]);
            }
        }
    }

    paned = gtk_paned_new(GTK_ORIENTATION_HORIZONTAL);
    gtk_paned_set_position(GTK_PANED(paned), 400);
    /* neither side is ever given less than it needs (it was cut off at
     * the edge); a wider window goes to the chat */
    gtk_paned_set_shrink_start_child(GTK_PANED(paned), FALSE);
    gtk_paned_set_shrink_end_child(GTK_PANED(paned), FALSE);
    gtk_paned_set_resize_start_child(GTK_PANED(paned), FALSE);

    /* settings: two tabs, each scrolling on its own */
    left = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_widget_set_size_request(left, 340, -1);
    app->settings_stack = gtk_stack_new();
    gtk_stack_set_transition_type(GTK_STACK(app->settings_stack),
                                  GTK_STACK_TRANSITION_TYPE_CROSSFADE);
    gtk_widget_set_vexpand(app->settings_stack, TRUE);
    conn = settings_page(app->settings_stack, "provider", "Provider & model");
    params = settings_page(app->settings_stack, "parameters", "Parameters");
    switcher = gtk_stack_switcher_new();
    gtk_stack_switcher_set_stack(GTK_STACK_SWITCHER(switcher),
                                 GTK_STACK(app->settings_stack));
    gtk_widget_set_halign(switcher, GTK_ALIGN_CENTER);
    gtk_widget_set_margin_top(switcher, 8);
    gtk_box_append(GTK_BOX(left), switcher);
    gtk_box_append(GTK_BOX(left), app->settings_stack);
    gtk_paned_set_start_child(GTK_PANED(paned), left);

    right = gtk_box_new(GTK_ORIENTATION_VERTICAL, 6);
    margins(right, 8);
    gtk_paned_set_end_child(GTK_PANED(paned), right);

    build_settings_pane(app, conn, params);
    g_signal_connect_swapped(app->settings_stack, "notify::visible-child-name",
                             G_CALLBACK(config_save_later), app);
    build_chat_pane(app, right);
    app->page = paned;
    g_object_set_data(G_OBJECT(paned), "app", app);
    g_object_set_data(G_OBJECT(app->chat_box), "app", app);
    if (!gtk_schemas_ok())
        no_emoji(paned);

    /* the tab: busy dot, name, close button */
    tab = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
    app->tab_busy = gtk_label_new("●");
    gtk_widget_add_css_class(app->tab_busy, "tab-busy");
    gtk_widget_set_visible(app->tab_busy, FALSE);
    app->tab_label = gtk_label_new(NULL);
    gtk_label_set_ellipsize(GTK_LABEL(app->tab_label), PANGO_ELLIPSIZE_END);
    gtk_label_set_max_width_chars(GTK_LABEL(app->tab_label), 24);
    x = gtk_button_new_from_icon_name("window-close-symbolic");
    gtk_widget_add_css_class(x, "flat");
    gtk_widget_add_css_class(x, "tab-close");
    gtk_widget_set_tooltip_text(x, "Close this chat tab (Ctrl+W)");
    gtk_widget_set_focus_on_click(x, FALSE);
    g_signal_connect(x, "clicked", G_CALLBACK(on_tab_close_clicked), app);
    app->tab_close = x;
    gtk_box_append(GTK_BOX(tab), app->tab_busy);
    gtk_box_append(GTK_BOX(tab), app->tab_label);
    gtk_box_append(GTK_BOX(tab), x);

    g_ptr_array_add(w->apps, app);
    n = gtk_notebook_append_page(nb, paned, tab);
    gtk_notebook_set_tab_reorderable(nb, paned, TRUE);
    apply_config(app);
    if (!first) {
        chat_note(app,
            "Pick a provider, paste its API key, load models, then send "
            "(Ctrl+Enter sends). Attach… adds images, text files and documents "
            "(PDF, Word, OpenDocument, …) to the next message. LaTeX in replies "
            "is shown typeset; links open in your web browser. Replies cut off "
            "by the token limit are continued automatically. Tick \"Web "
            "search\" under Parameters to let the model look things up; the "
            "line under it says how that provider does it and what is still "
            "missing. " TAB_HELP, FALSE);
        if (!gtk_schemas_ok())
            chat_note(app, SCHEMA_FIX, TRUE);
    } else {
        chat_note(app, "A new chat tab, with settings of its own: pick its "
                       "provider and model on the left. " TAB_HELP, FALSE);
    }
    tab_refresh(app);
    tabs_close_buttons(w);
    gtk_notebook_set_current_page(nb, n);
    return app;
}

static void tab_step(Win *w, int dir)
{
    GtkNotebook *nb = GTK_NOTEBOOK(w->notebook);
    int n = gtk_notebook_get_n_pages(nb), cur = gtk_notebook_get_current_page(nb);

    if (n > 1)
        gtk_notebook_set_current_page(nb, ((cur + dir) % n + n) % n);
}

static gboolean sc_tab_next(GtkWidget *wd, GVariant *args, gpointer data)
{
    (void)wd;
    (void)args;
    tab_step(data, +1);
    return TRUE;
}

static gboolean sc_tab_prev(GtkWidget *wd, GVariant *args, gpointer data)
{
    (void)wd;
    (void)args;
    tab_step(data, -1);
    return TRUE;
}

static gboolean sc_tab_new(GtkWidget *wd, GVariant *args, gpointer data)
{
    Win *w = data;

    (void)wd;
    (void)args;
    app_new(w, tab_current(w));
    return TRUE;
}

static gboolean sc_tab_close(GtkWidget *wd, GVariant *args, gpointer data)
{
    App *app = tab_current(data);

    (void)wd;
    (void)args;
    if (app)
        tab_close(app, TRUE);
    return TRUE;
}

static void on_tab_new_clicked(GtkButton *b, gpointer data)
{
    (void)b;
    sc_tab_new(NULL, NULL, data);
}

/* window-wide keys, seen before the focused widget (a text view would
 * take Ctrl+PageUp/PageDown for itself) */
static void tab_shortcuts(Win *w)
{
    static const struct {
        const char *keys;
        GtkShortcutFunc fn;
    } k[] = {
        { "<Control>Page_Down", sc_tab_next },
        { "<Control>Page_Up", sc_tab_prev },
        { "<Control>Tab", sc_tab_next },
        { "<Control><Shift>ISO_Left_Tab", sc_tab_prev },
        { "<Control>t", sc_tab_new },
        { "<Control>w", sc_tab_close },
    };
    GtkEventController *sc = gtk_shortcut_controller_new();
    guint i;

    gtk_event_controller_set_propagation_phase(sc, GTK_PHASE_CAPTURE);
    gtk_shortcut_controller_set_scope(GTK_SHORTCUT_CONTROLLER(sc),
                                      GTK_SHORTCUT_SCOPE_LOCAL);
    for (i = 0; i < G_N_ELEMENTS(k); i++)
        gtk_shortcut_controller_add_shortcut(GTK_SHORTCUT_CONTROLLER(sc),
            gtk_shortcut_new(gtk_shortcut_trigger_parse_string(k[i].keys),
                             gtk_callback_action_new(k[i].fn, w, NULL)));
    gtk_widget_add_controller(GTK_WIDGET(w->win), sc);
}

static void activate(GtkApplication *gtkapp, gpointer user)
{
    GtkWindow *have = gtk_application_get_active_window(gtkapp);
    GtkWidget *plus;
    Win *w;

    (void)user;
    if (have) {            /* launched again: raise the window we have */
        gtk_window_present(have);
        return;
    }
    w = g_new0(Win, 1);
    w->gtkapp = gtkapp;
    w->apps = g_ptr_array_new();
    w->closing = g_ptr_array_new();
    w->win = GTK_WINDOW(gtk_application_window_new(gtkapp));
    gtk_window_set_title(w->win, APP_TITLE);
    gtk_window_set_default_size(w->win, 1150, 780);
    load_css();

    w->notebook = gtk_notebook_new();
    gtk_notebook_set_scrollable(GTK_NOTEBOOK(w->notebook), TRUE);
    plus = gtk_button_new_from_icon_name("list-add-symbolic");
    gtk_widget_add_css_class(plus, "flat");
    gtk_widget_set_tooltip_text(plus, "New chat tab, with its own provider and "
                                      "model (Ctrl+T)");
    gtk_widget_set_focus_on_click(plus, FALSE);
    g_signal_connect(plus, "clicked", G_CALLBACK(on_tab_new_clicked), w);
    gtk_notebook_set_action_widget(GTK_NOTEBOOK(w->notebook), plus, GTK_PACK_END);
    gtk_window_set_child(w->win, w->notebook);
    tab_shortcuts(w);

    if (!gtk_schemas_ok())
        g_printerr("ollama-gui: %s\n", SCHEMA_FIX);
    app_new(w, NULL);
    g_signal_connect_after(w->notebook, "switch-page", G_CALLBACK(on_tab_switched), w);
    gtk_window_present(w->win);
    w->tick_id = g_timeout_add(300, tabs_tick, w);

    g_signal_connect(w->win, "close-request", G_CALLBACK(on_close_request), w);
    g_signal_connect(gtkapp, "shutdown", G_CALLBACK(on_shutdown), w);
}

/* XDG_DATA_DIRS set without the system's share directories hides GTK's
 * settings schemas (see gtk_schemas_ok); put them back at the end */
static void xdg_dirs_repair(void)
{
    static const char *const std[] = { "/usr/local/share", "/usr/share" };
    const char *d = g_getenv("XDG_DATA_DIRS");
    GString *g;
    char **v;
    guint i, k;

    if (!d || !*d)                         /* unset: the default has both */
        return;
    g = g_string_new(d);
    v = g_strsplit(d, ":", -1);
    for (k = 0; k < G_N_ELEMENTS(std); k++) {
        gboolean have = FALSE;

        for (i = 0; v[i] && !have; i++) {
            gsize n = strlen(v[i]);

            while (n > 1 && v[i][n - 1] == '/')
                n--;
            have = n == strlen(std[k]) && !strncmp(v[i], std[k], n);
        }
        if (!have)
            g_string_append_printf(g, ":%s", std[k]);
    }
    if (strcmp(g->str, d))
        g_setenv("XDG_DATA_DIRS", g->str, TRUE);
    g_strfreev(v);
    g_string_free(g, TRUE);
}

int main(int argc, char **argv)
{
    GtkApplication *gtkapp;
    int status;

    xdg_dirs_repair();
    curl_global_init(CURL_GLOBAL_DEFAULT);   /* not thread-safe if implicit */
    gtkapp = gtk_application_new("org.example.cloudchat", APP_FLAGS);
    g_signal_connect(gtkapp, "activate", G_CALLBACK(activate), NULL);
    status = g_application_run(G_APPLICATION(gtkapp), argc, argv);
    g_object_unref(gtkapp);
    curl_global_cleanup();
    return status;
}
