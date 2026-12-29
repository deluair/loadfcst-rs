*! version 0.1.0  29dec2026
*! loadfcst — Zero-dependency Stata wrapper for the pure-Rust `loadfcst` CLI binary
*! (crate `loadfcst-cli`). Exports active data via temporary CSV, invokes `shell`,
*! parses JSON output in built-in Mata (zero SSC packages), and stores results in
*! `e()` and `r()` scalars, matrices, and macros.
*!
*! Syntax:
*!   loadfcst [varlist] [if] [in] [, Model(string) BINary(string) THReads(integer 0)
*!       SYNthetic(integer 0) LAGhours(integer 0) MAdays(integer 0) KNOTs(integer 8)
*!       HORizon(integer 24) SCENarios(integer 3) FOLDs(integer 30) RUNs(integer 3)
*!       INput(string) OUTput(string) QUIetly]
*!
*! Examples:
*!   import delimited "benchmarks/data/parity.csv", clear varnames(1) asdouble
*!   loadfcst, model(estimate) threads(4)
*!   display e(tao_hong_r2) "  " r(tao_hong_r2)
*!   matrix list e(impacts)
*!
*!   import delimited "benchmarks/data/eia_state_monthly_panel_real.csv", clear varnames(1) asdouble
*!   loadfcst, model(estimate)
*!   ereturn list
*!   return list

program define loadfcst, eclass
    version 16.0
    syntax [varlist(default=none)] [if] [in] [, ///
        Model(string)          ///
        BINary(string)         ///
        THReads(integer 0)     ///
        SYNthetic(integer 0)   ///
        LAGhours(integer 0)    ///
        MAdays(integer 0)      ///
        KNOTs(integer 8)       ///
        HORizon(integer 24)    ///
        SCENarios(integer 3)   ///
        FOLDs(integer 30)      ///
        RUNs(integer 3)        ///
        INput(string)          ///
        OUTput(string)         ///
        QUIetly                ///
    ]

    if `"`model'"' == "" {
        local model "estimate"
    }
    local model = lower(strtrim(`"`model'"'))

    local valid_models "estimate parity bench demo info tao-hong spline temp-bins hdd-cdd dshw quantile climate-stress backtest"
    if !`: list model in valid_models' {
        display as error `"loadfcst: unknown model(`model'); valid models: `valid_models'"'
        exit 198
    }

    if `"`input'"' != "" & `synthetic' > 0 {
        display as error "loadfcst: specify either input() or synthetic(), not both"
        exit 198
    }

    * Locate loadfcst.ado path so Mata can check ../../target/release/loadfcst.
    local adopath_fn ""
    capture quietly findfile loadfcst.ado
    if _rc == 0 {
        local adopath_fn `"`r(fn)'"'
    }

    * Resolve compiled Rust binary path via Mata.
    local bin ""
    mata: _lf_ado_find_binary(`"`binary'"', `"`adopath_fn'"', `"`c(os)'"')
    if `"`bin'"' == "" {
        display as error "loadfcst: compiled Rust binary `loadfcst` not found."
        display as error "Build with `cargo build --release --workspace`, pass binary(path), or set LOADFCST_BIN."
        exit 601
    }

    * Prepare input CSV (existing file, active Stata dataset via temp CSV, or synthetic).
    tempfile tmpcsv tmpjson tmperr
    local use_memory = 0
    local in_flag ""

    if `"`model'"' != "info" & `"`model'"' != "demo" {
        if `"`input'"' != "" {
            capture confirm file `"`input'"'
            if _rc != 0 {
                display as error `"loadfcst: input file not found: `input'"'
                exit 601
            }
            local in_flag `"--input "`input'""'
        }
        else if `synthetic' > 0 {
            local in_flag "--synthetic `synthetic'"
        }
        else {
            if _N == 0 {
                display as error "loadfcst: no observations in memory; load data or specify input() or synthetic()"
                exit 2000
            }
            marksample touse, novarlist
            quietly count if `touse'
            if r(N) == 0 {
                error 2000
            }
            if `"`varlist'"' != "" {
                quietly export delimited `varlist' if `touse' using "`tmpcsv'", replace
            }
            else {
                quietly export delimited if `touse' using "`tmpcsv'", replace
            }
            local use_memory = 1
            local in_flag `"--input "`tmpcsv'""'
        }
    }
    else if `"`model'"' == "demo" & `synthetic' > 0 {
        local in_flag "--synthetic `synthetic'"
    }

    * Assemble CLI flags for the requested subcommand.
    local json_path "`tmpjson'"
    if `"`output'"' != "" {
        local json_path `"`output'"'
    }
    capture erase `"`json_path'"'

    local extra ""
    if `"`model'"' != "info" {
        local extra "`extra' --threads `threads'"
    }
    if `"`model'"' == "tao-hong" {
        local extra "`extra' --lag-hours `laghours' --ma-days `madays'"
    }
    else if `"`model'"' == "spline" {
        local extra "`extra' --knots `knots'"
    }
    else if `"`model'"' == "dshw" {
        local extra "`extra' --horizon `horizon'"
    }
    else if `"`model'"' == "climate-stress" {
        local extra "`extra' --scenarios `scenarios'"
    }
    else if `"`model'"' == "backtest" {
        local extra "`extra' --folds `folds' --horizon `horizon'"
    }
    else if `"`model'"' == "bench" {
        local extra "`extra' --runs `runs'"
    }

    local json_flag_cmds "info demo tao-hong spline temp-bins hdd-cdd dshw quantile climate-stress backtest"
    local jflag ""
    if `: list model in json_flag_cmds' {
        local jflag "--json"
    }

    * Invoke the compiled Rust binary via Stata `shell`.
    if "`c(os)'" == "Windows" {
        local shcmd `"""`bin'" `model' `in_flag' `extra' `jflag' --output "`json_path'" >NUL 2>"`tmperr'"""'
    }
    else {
        local shcmd `""`bin'" `model' `in_flag' `extra' `jflag' --output "`json_path'" >"/dev/null" 2>"`tmperr'""'
    }
    quietly shell `shcmd'

    capture confirm file `"`json_path'"'
    if _rc != 0 {
        local errmsg ""
        mata: _lf_ado_read_err(`"`tmperr'"')
        display as error `"loadfcst: Rust CLI (`model') failed."'
        if `"`errmsg'"' != "" {
            display as error `"`errmsg'"'
        }
        exit 198
    }

    * Parse structured JSON output in Mata into temporary scalars, locals, and matrices.
    local _lf_snames ""
    local _lf_lnames ""
    local _lf_mnames ""
    local _lf_post_b ""
    local _lf_nobs ""
    mata: _lf_ado_load_json(`"`json_path'"')

    * Post e() results cleanly (posting e(b) when a canonical coefficient vector exists).
    if `"`_lf_post_b'"' != "" {
        tempname b_post
        matrix `b_post' = `_lf_post_b'
        if `use_memory' == 1 {
            if `"`_lf_nobs'"' != "" {
                ereturn post `b_post', esample(`touse') obs(`_lf_nobs')
            }
            else {
                ereturn post `b_post', esample(`touse')
            }
        }
        else {
            if `"`_lf_nobs'"' != "" {
                ereturn post `b_post', obs(`_lf_nobs')
            }
            else {
                ereturn post `b_post'
            }
        }
    }
    else {
        if `use_memory' == 1 {
            if `"`_lf_nobs'"' != "" {
                ereturn post, esample(`touse') obs(`_lf_nobs')
            }
            else {
                ereturn post, esample(`touse')
            }
        }
        else {
            ereturn clear
            if `"`_lf_nobs'"' != "" {
                ereturn scalar N = `_lf_nobs'
            }
        }
    }

    * Store all parsed scalars into e() and keep temp copies for mirroring into r().
    foreach s of local _lf_snames {
        if "`s'" != "N" | `"`_lf_post_b'"' == "" {
            ereturn scalar `s' = scalar(_lf_sc_`s')
        }
    }
    ereturn local cmd "loadfcst"
    ereturn local model `"`model'"'
    ereturn local binary `"`bin'"'
    foreach l of local _lf_lnames {
        ereturn local `l' `"`_lf_lc_`l''"'
    }
    foreach m of local _lf_mnames {
        if "`m'" != "b" {
            tempname mcopy
            matrix `mcopy' = _lf_mt_`m'
            ereturn matrix `m' = `mcopy'
        }
        capture matrix drop _lf_mt_`m'
    }
    if `"`_lf_post_b'"' != "" {
        capture matrix drop `_lf_post_b'
    }

    * Mirror key scalars and macros into r() via rclass helper (leaves e() intact).
    _loadfcst_post_r, snames(`_lf_snames') model(`"`model'"') binary(`"`bin'"')

    * Clean up temporary Mata-created global scalars.
    foreach s of local _lf_snames {
        capture scalar drop _lf_sc_`s'
    }

    * Concise summary display unless `quietly` was specified.
    if "`quietly'" == "" {
        display as text ""
        display as text "{hline 72}"
        display as result " loadfcst" as text " (pure base Rust CLI) — model: " as result "`model'"
        if `"`e(dataset_kind)'"' != "" {
            if !missing(e(elapsed_ms)) {
                display as text " Dataset: " as result `"`e(dataset_kind)'"' ///
                    as text "   N = " as result %9.0fc e(N) ///
                    as text "   Elapsed = " as result %8.2f e(elapsed_ms) as text " ms"
            }
            else {
                display as text " Dataset: " as result `"`e(dataset_kind)'"' ///
                    as text "   N = " as result %9.0fc e(N)
            }
        }
        else if !missing(e(N)) {
            display as text " N = " as result %9.0fc e(N)
        }
        display as text "{hline 72}"
        if "`model'" == "estimate" & `"`e(dataset_kind)'"' == "hourly_load_temp" {
            display as text "  Tao Hong (285 cols) : R2 = " as result %8.5f e(tao_hong_r2) ///
                as text "  RMSE = " as result %8.2f e(tao_hong_rmse) ///
                as text "  MAPE = " as result %6.3f e(tao_hong_mape_pct) as text "%"
            display as text "  Penalized B-Spline  : lambda = " as result %10.4g e(spline_lambda) ///
                as text "  EDF = " as result %6.2f e(spline_edf)
            display as text "  HDD/CDD Quadratic   : HDD = " as result %8.2f e(hdd_slope) ///
                as text "  CDD = " as result %8.2f e(cdd_slope) ///
                as text "  R2 = " as result %7.4f e(hdd_r2)
            display as text "  CMIP6 Peak Baseline : " as result %9.1f e(baseline_peak_mw) ///
                as text " MW   Max dPeak = " as result %+8.1f e(delta_peak_mw_max) as text " MW"
        }
        else if "`model'" == "estimate" & `"`e(dataset_kind)'"' == "eia_state_panel" {
            display as text "  Panel OLS           : R2 = " as result %8.5f e(r2) ///
                as text "  RSS = " as result %9.4f e(rss) ///
                as text "  AIC = " as result %9.2f e(aic)
            display as text "  Multi-Quantile (5q) : Mean Pinball Loss = " as result %9.5f e(mean_pinball_loss)
            display as text "  Stored matrices     : e(b), e(se_ols), e(se_hac_l4), e(se_dk_l2), e(se_cluster_state), e(quantiles)"
        }
        else {
            foreach s of local _lf_snames {
                if "`s'" != "N" {
                    display as text "  " %-24s "`s'" " = " as result %12.6g e(`s')
                }
            }
        }
        display as text "{hline 72}"
        display as text " Results stored in e() and r() (run `ereturn list` or `return list`)."
    }
end

program define _loadfcst_post_r, rclass
    version 16.0
    syntax , [SNAMES(string) MODEL(string) BINARY(string)]
    foreach s of local snames {
        capture return scalar `s' = scalar(_lf_sc_`s')
    }
    return local cmd "loadfcst"
    return local model `"`model'"'
    return local binary `"`binary'"'
end

* ===========================================================================
* Built-in Mata engine: binary resolution & recursive-descent JSON parser
* (zero external SSC packages)
* ===========================================================================
mata:
mata set matastrict on

string scalar _lf_ado_path_join(string scalar a, string scalar b)
{
    string scalar sep
    if (a == "") return(b)
    sep = substr(a, strlen(a), 1)
    if (sep == "/" | sep == "\") return(a + b)
    return(a + "/" + b)
}

string scalar _lf_ado_dirname(string scalar p)
{
    real scalar i, n
    string scalar ch
    n = strlen(p)
    for (i = n; i >= 1; i--) {
        ch = substr(p, i, 1)
        if (ch == "/" | ch == "\") {
            if (i == 1) return(ch)
            return(substr(p, 1, i - 1))
        }
    }
    return(".")
}

void _lf_ado_find_binary(string scalar explicit_bin, string scalar ado_file, string scalar os_name)
{
    real scalar is_win, i, j, k, pos, start, plen
    string rowvector names, profs, roots
    string scalar env_bin, cargo_t, cand, path_env, sep, root, dirpart

    is_win = (os_name == "Windows")
    names = is_win ? ("loadfcst.exe", "loadfcst-cli.exe") : ("loadfcst", "loadfcst-cli")
    profs = ("release", "debug")

    if (strtrim(explicit_bin) != "") {
        if (fileexists(explicit_bin)) {
            st_local("bin", explicit_bin)
        }
        return
    }

    env_bin = envget("LOADFCST_BIN")
    if (env_bin != "" & fileexists(env_bin)) {
        st_local("bin", env_bin)
        return
    }

    cargo_t = envget("CARGO_TARGET_DIR")
    if (cargo_t != "") {
        for (i = 1; i <= cols(profs); i++) {
            for (j = 1; j <= cols(names); j++) {
                cand = _lf_ado_path_join(_lf_ado_path_join(cargo_t, profs[i]), names[j])
                if (fileexists(cand)) {
                    st_local("bin", cand)
                    return
                }
            }
        }
    }

    roots = (pwd(), _lf_ado_dirname(pwd()), _lf_ado_dirname(_lf_ado_dirname(pwd())))
    if (ado_file != "") {
        root = _lf_ado_dirname(_lf_ado_dirname(_lf_ado_dirname(ado_file)))
        roots = (root, roots)
    }
    for (i = 1; i <= cols(roots); i++) {
        for (j = 1; j <= cols(profs); j++) {
            for (k = 1; k <= cols(names); k++) {
                cand = _lf_ado_path_join(_lf_ado_path_join(_lf_ado_path_join(roots[i], "target"), profs[j]), names[k])
                if (fileexists(cand)) {
                    st_local("bin", cand)
                    return
                }
            }
        }
    }

    path_env = envget("PATH")
    if (path_env != "") {
        sep = is_win ? ";" : ":"
        plen = strlen(path_env)
        start = 1
        for (pos = 1; pos <= plen + 1; pos++) {
            if (pos > plen | substr(path_env, pos, 1) == sep) {
                dirpart = substr(path_env, start, pos - start)
                start = pos + 1
                if (dirpart != "") {
                    for (j = 1; j <= cols(names); j++) {
                        cand = _lf_ado_path_join(dirpart, names[j])
                        if (fileexists(cand)) {
                            st_local("bin", cand)
                            return
                        }
                    }
                }
            }
        }
    }
}

void _lf_ado_read_err(string scalar path)
{
    string colvector lines
    if (!fileexists(path)) return
    lines = cat(path)
    if (rows(lines) == 0) return
    st_local("errmsg", invtokens(lines', " | "))
}

// ---------------------------------------------------------------------------
// Recursive-descent JSON scanner over full document string
// ---------------------------------------------------------------------------

void _lf_ado_skip_ws(string scalar s, real scalar p, real scalar n)
{
    string scalar ch
    while (p <= n) {
        ch = substr(s, p, 1)
        if (ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) {
            p++
        }
        else {
            break
        }
    }
}

string scalar _lf_ado_parse_str(string scalar s, real scalar p, real scalar n)
{
    string scalar out, ch, esc
    out = ""
    if (p > n | substr(s, p, 1) != char(34)) {
        _error(3498, "loadfcst: expected JSON string quote")
    }
    p++
    while (p <= n) {
        ch = substr(s, p, 1)
        p++
        if (ch == char(34)) {
            return(out)
        }
        if (ch == "\" & p <= n) {
            esc = substr(s, p, 1)
            p++
            if (esc == "n") out = out + char(10)
            else if (esc == "r") out = out + char(13)
            else if (esc == "t") out = out + char(9)
            else if (esc == "u" & p + 3 <= n) {
                p = p + 4
                out = out + "?"
            }
            else out = out + esc
        }
        else {
            out = out + ch
        }
    }
    _error(3498, "loadfcst: unterminated JSON string")
    return(out)
}

real scalar _lf_ado_parse_num(string scalar s, real scalar p, real scalar n)
{
    real scalar start
    string scalar ch
    start = p
    while (p <= n) {
        ch = substr(s, p, 1)
        if ((ch >= "0" & ch <= "9") | ch == "-" | ch == "+" | ch == "." | ch == "e" | ch == "E") {
            p++
        }
        else {
            break
        }
    }
    return(strtoreal(substr(s, start, p - start)))
}

void _lf_ado_skip_val(string scalar s, real scalar p, real scalar n)
{
    string scalar ch
    _lf_ado_skip_ws(s, p, n)
    if (p > n) return
    ch = substr(s, p, 1)
    if (ch == char(34)) {
        (void) _lf_ado_parse_str(s, p, n)
        return
    }
    if (ch == "{") {
        p++
        _lf_ado_skip_ws(s, p, n)
        if (p <= n & substr(s, p, 1) == "}") {
            p++
            return
        }
        while (p <= n) {
            _lf_ado_skip_ws(s, p, n)
            (void) _lf_ado_parse_str(s, p, n)
            _lf_ado_skip_ws(s, p, n)
            if (p <= n & substr(s, p, 1) == ":") p++
            _lf_ado_skip_val(s, p, n)
            _lf_ado_skip_ws(s, p, n)
            if (p <= n & substr(s, p, 1) == ",") {
                p++
            }
            else if (p <= n & substr(s, p, 1) == "}") {
                p++
                break
            }
            else {
                break
            }
        }
        return
    }
    if (ch == "[") {
        p++
        _lf_ado_skip_ws(s, p, n)
        if (p <= n & substr(s, p, 1) == "]") {
            p++
            return
        }
        while (p <= n) {
            _lf_ado_skip_val(s, p, n)
            _lf_ado_skip_ws(s, p, n)
            if (p <= n & substr(s, p, 1) == ",") {
                p++
            }
            else if (p <= n & substr(s, p, 1) == "]") {
                p++
                break
            }
            else {
                break
            }
        }
        return
    }
    if (ch == "t") {
        p = p + 4
        return
    }
    if (ch == "f") {
        p = p + 5
        return
    }
    if (ch == "n") {
        p = p + 4
        return
    }
    (void) _lf_ado_parse_num(s, p, n)
}

real rowvector _lf_ado_parse_num_vec(string scalar s, real scalar p, real scalar n)
{
    real rowvector v
    real scalar val
    v = J(1, 0, .)
    p++ // consume '['
    _lf_ado_skip_ws(s, p, n)
    if (p <= n & substr(s, p, 1) == "]") {
        p++
        return(v)
    }
    while (p <= n) {
        _lf_ado_skip_ws(s, p, n)
        if (substr(s, p, 1) == "n") {
            p = p + 4
            val = .
        }
        else {
            val = _lf_ado_parse_num(s, p, n)
        }
        v = (v, val)
        _lf_ado_skip_ws(s, p, n)
        if (p <= n & substr(s, p, 1) == ",") {
            p++
        }
        else if (p <= n & substr(s, p, 1) == "]") {
            p++
            break
        }
        else {
            break
        }
    }
    return(v)
}

string scalar _lf_ado_clean_name(string scalar raw)
{
    string scalar nm
    nm = strtoname(raw)
    if (strlen(nm) > 24) {
        nm = substr(nm, 1, 24)
    }
    return(nm)
}

string scalar _lf_ado_short_prefix(string scalar prefix)
{
    if (prefix == "tao_hong" | prefix == "tao_hong_vanilla") return("th")
    if (prefix == "penalized_spline" | prefix == "penalized_spline_fixed") return("sp")
    if (prefix == "hdd_cdd" | prefix == "hdd_cdd_quadratic") return("hc")
    if (prefix == "temperature_bins") return("tb")
    if (prefix == "multi_quantile_pinball") return("mq")
    if (prefix == "dshw_fixed") return("dshw")
    if (prefix == "cmip6_stress" | prefix == "cmip6_point_stress") return("cmip6")
    if (prefix == "component_median_ms") return("ms")
    if (prefix == "estimates") return("est")
    return(_lf_ado_clean_name(prefix))
}

string scalar _lf_ado_map_scalar_name(string scalar prefix, string scalar key)
{
    string scalar sp
    if (prefix == "") {
        if (key == "n_obs") return("N")
        if (key == "r_squared") return("r2")
        if (key == "adj_r_squared") return("r2_a")
        return(_lf_ado_clean_name(key))
    }
    if (prefix == "tao_hong") {
        if (key == "r_squared") return("tao_hong_r2")
        if (key == "adj_r_squared") return("tao_hong_r2_a")
        return(_lf_ado_clean_name("tao_hong_" + key))
    }
    if (prefix == "penalized_spline") {
        if (key == "edf_total") return("spline_edf")
        return(_lf_ado_clean_name("spline_" + key))
    }
    if (prefix == "hdd_cdd") {
        if (key == "r_squared") return("hdd_r2")
        if (key == "hdd_slope" | key == "cdd_slope" | key == "hdd_quad" | key == "cdd_quad" | key == "base_heat_c" | key == "base_cool_c") {
            return(_lf_ado_clean_name(key))
        }
        return(_lf_ado_clean_name("hdd_" + key))
    }
    if (prefix == "temperature_bins") {
        if (key == "r_squared") return("temp_bins_r2")
        return(_lf_ado_clean_name("bins_" + key))
    }
    if (prefix == "cmip6_stress") {
        if (key == "elapsed_ms") return("cmip6_elapsed_ms")
        return(_lf_ado_clean_name(key))
    }
    sp = _lf_ado_short_prefix(prefix)
    if (key == "r_squared") return(_lf_ado_clean_name(sp + "_r2"))
    if (key == "adj_r_squared") return(_lf_ado_clean_name(sp + "_r2_a"))
    return(_lf_ado_clean_name(sp + "_" + key))
}

string scalar _lf_ado_map_matrix_name(string scalar prefix, string scalar key)
{
    string scalar sp, sk
    if (prefix == "") {
        if (key == "coefficients") return("b")
        if (key == "std_errors_driscoll_kraay_l2") return("se_dk_l2")
        if (key == "std_errors_cluster_state") return("se_cluster_state")
        if (key == "std_errors_hac_l4") return("se_hac_l4")
        if (key == "std_errors_ols") return("se_ols")
        return(_lf_ado_clean_name(key))
    }
    if (prefix == "tao_hong") {
        if (key == "coefficients") return("b_tao_hong")
        if (key == "std_errors_ols") return("se_ols_tao_hong")
        if (key == "std_errors_hac") return("se_hac_tao_hong")
        return(_lf_ado_clean_name("th_" + key))
    }
    if (prefix == "penalized_spline") {
        if (key == "coefficients") return("b_spline")
        return(_lf_ado_clean_name("sp_" + key))
    }
    if (prefix == "hdd_cdd") {
        if (key == "coefficients") return("b_hdd_cdd")
        if (key == "std_errors_hac") return("se_hac_hdd_cdd")
        return(_lf_ado_clean_name("hc_" + key))
    }
    sp = _lf_ado_short_prefix(prefix)
    sk = key
    if (sk == "coefficients") sk = "b"
    else if (sk == "std_errors_ols") sk = "se_ols"
    else if (sk == "std_errors_hc1") sk = "se_hc1"
    else if (sk == "std_errors_hac_bartlett_l24" | sk == "std_errors_hac_l24") sk = "se_hac_l24"
    return(_lf_ado_clean_name(sp + "_" + sk))
}

// Parse an array of JSON objects into a numeric Stata matrix (one row per object).
void _lf_ado_parse_obj_array(
    string scalar s,
    real scalar p,
    real scalar n,
    string scalar mat_key,
    string rowvector snames,
    string rowvector mnames
)
{
    string rowvector col_keys, row_keys
    real rowvector row_vals, cv
    real matrix M
    real scalar r, c_idx, max_dpeak, max_denergy, max_exc, fv, jj
    string scalar fk, fch, mnm
    string matrix cstripe

    p++ // consume '['
    _lf_ado_skip_ws(s, p, n)
    if (p <= n & substr(s, p, 1) == "]") {
        p++
        return
    }

    col_keys = J(1, 0, "")
    M = J(0, 0, .)
    r = 0
    max_dpeak = .
    max_denergy = .
    max_exc = .

    while (p <= n) {
        _lf_ado_skip_ws(s, p, n)
        if (substr(s, p, 1) != "{") {
            _lf_ado_skip_val(s, p, n)
        }
        else {
            p++ // consume '{'
            r++
            row_vals = J(1, 0, .)
            row_keys = J(1, 0, "")
            _lf_ado_skip_ws(s, p, n)
            if (p <= n & substr(s, p, 1) == "}") {
                p++
            }
            else {
                while (p <= n) {
                    _lf_ado_skip_ws(s, p, n)
                    fk = _lf_ado_parse_str(s, p, n)
                    _lf_ado_skip_ws(s, p, n)
                    if (p <= n & substr(s, p, 1) == ":") p++
                    _lf_ado_skip_ws(s, p, n)
                    fch = substr(s, p, 1)
                    if ((fch >= "0" & fch <= "9") | fch == "-") {
                        fv = _lf_ado_parse_num(s, p, n)
                        row_keys = (row_keys, _lf_ado_clean_name(fk))
                        row_vals = (row_vals, fv)
                        if (fk == "delta_peak_mw" & (missing(max_dpeak) | fv > max_dpeak)) max_dpeak = fv
                        if (fk == "delta_energy_pct" & (missing(max_denergy) | fv > max_denergy)) max_denergy = fv
                        if (fk == "exceedance_hours" & (missing(max_exc) | fv > max_exc)) max_exc = fv
                    }
                    else if (fch == "n") {
                        p = p + 4
                        row_keys = (row_keys, _lf_ado_clean_name(fk))
                        row_vals = (row_vals, .)
                    }
                    else if (fch == "[" & fk == "coefficients") {
                        cv = _lf_ado_parse_num_vec(s, p, n)
                        for (jj = 1; jj <= cols(cv); jj++) {
                            row_keys = (row_keys, "b" + strofreal(jj))
                            row_vals = (row_vals, cv[jj])
                        }
                    }
                    else {
                        _lf_ado_skip_val(s, p, n)
                    }
                    _lf_ado_skip_ws(s, p, n)
                    if (p <= n & substr(s, p, 1) == ",") {
                        p++
                    }
                    else if (p <= n & substr(s, p, 1) == "}") {
                        p++
                        break
                    }
                    else {
                        break
                    }
                }
            }
            if (cols(row_vals) > 0) {
                if (rows(M) == 0) {
                    col_keys = row_keys
                    M = row_vals
                }
                else if (cols(row_vals) == cols(M)) {
                    M = M \ row_vals
                }
            }
        }
        _lf_ado_skip_ws(s, p, n)
        if (p <= n & substr(s, p, 1) == ",") {
            p++
        }
        else if (p <= n & substr(s, p, 1) == "]") {
            p++
            break
        }
        else {
            break
        }
    }

    if (rows(M) > 0 & cols(M) > 0) {
        mnm = _lf_ado_clean_name(mat_key)
        st_matrix("_lf_mt_" + mnm, M)
        cstripe = J(cols(col_keys), 2, "")
        for (c_idx = 1; c_idx <= cols(col_keys); c_idx++) {
            cstripe[c_idx, 2] = col_keys[c_idx]
        }
        st_matrixcolstripe("_lf_mt_" + mnm, cstripe)
        mnames = (mnames, mnm)
    }

    if (!missing(max_dpeak)) {
        st_numscalar("_lf_sc_delta_peak_mw_max", max_dpeak)
        snames = (snames, "delta_peak_mw_max")
    }
    if (!missing(max_denergy)) {
        st_numscalar("_lf_sc_delta_energy_pct_max", max_denergy)
        snames = (snames, "delta_energy_pct_max")
    }
    if (!missing(max_exc)) {
        st_numscalar("_lf_sc_exceedance_hours_max", max_exc)
        snames = (snames, "exceedance_hours_max")
    }
}

void _lf_ado_walk_object(
    string scalar s,
    real scalar p,
    real scalar n,
    string scalar prefix,
    string rowvector snames,
    string rowvector lnames,
    string rowvector mnames
)
{
    string scalar key, ch, sub_prefix, peek, mnm, sval, lnm, snm
    real scalar q, num
    real rowvector vec

    p++ // consume '{'
    _lf_ado_skip_ws(s, p, n)
    if (p <= n & substr(s, p, 1) == "}") {
        p++
        return
    }
    while (p <= n) {
        _lf_ado_skip_ws(s, p, n)
        key = _lf_ado_parse_str(s, p, n)
        _lf_ado_skip_ws(s, p, n)
        if (p <= n & substr(s, p, 1) == ":") p++
        _lf_ado_skip_ws(s, p, n)
        if (p > n) break
        ch = substr(s, p, 1)

        if (ch == "{") {
            sub_prefix = (prefix == "") ? key : (prefix + "_" + key)
            _lf_ado_walk_object(s, p, n, sub_prefix, snames, lnames, mnames)
        }
        else if (ch == "[") {
            // Peek next non-whitespace char inside '[' to distinguish numeric vs object array.
            q = p + 1
            _lf_ado_skip_ws(s, q, n)
            peek = (q <= n) ? substr(s, q, 1) : "]"
            if (peek == "{") {
                _lf_ado_parse_obj_array(s, p, n, key, snames, mnames)
            }
            else if ((peek >= "0" & peek <= "9") | peek == "-") {
                vec = _lf_ado_parse_num_vec(s, p, n)
                if (cols(vec) > 0 & cols(vec) <= 800) {
                    mnm = _lf_ado_map_matrix_name(prefix, key)
                    st_matrix("_lf_mt_" + mnm, vec)
                    mnames = (mnames, mnm)
                }
            }
            else {
                _lf_ado_skip_val(s, p, n)
            }
        }
        else if (ch == char(34)) {
            sval = _lf_ado_parse_str(s, p, n)
            if (prefix == "" & (key == "dataset_kind" | key == "version" | key == "source" | key == "crate")) {
                lnm = _lf_ado_clean_name(key)
                st_local("_lf_lc_" + lnm, sval)
                lnames = (lnames, lnm)
            }
        }
        else if ((ch >= "0" & ch <= "9") | ch == "-") {
            num = _lf_ado_parse_num(s, p, n)
            snm = _lf_ado_map_scalar_name(prefix, key)
            st_numscalar("_lf_sc_" + snm, num)
            snames = (snames, snm)
            if (snm == "N") {
                st_local("_lf_nobs", strofreal(num, "%16.0f"))
            }
        }
        else {
            _lf_ado_skip_val(s, p, n)
        }

        _lf_ado_skip_ws(s, p, n)
        if (p <= n & substr(s, p, 1) == ",") {
            p++
        }
        else if (p <= n & substr(s, p, 1) == "}") {
            p++
            break
        }
        else {
            break
        }
    }
}

void _lf_ado_load_json(string scalar path)
{
    string colvector lines
    string scalar txt, post_mat
    real scalar p, n, i
    string rowvector snames, lnames, mnames, us, um, ul
    real matrix bmat, hmat
    string matrix cstripe

    lines = cat(path)
    txt = invtokens(lines', char(10))
    n = strlen(txt)
    p = 1
    _lf_ado_skip_ws(txt, p, n)

    snames = J(1, 0, "")
    lnames = J(1, 0, "")
    mnames = J(1, 0, "")

    if (p <= n & substr(txt, p, 1) == "{") {
        _lf_ado_walk_object(txt, p, n, "", snames, lnames, mnames)
    }

    // Attach clean column stripes to canonical coefficient vector if present.
    post_mat = ""
    for (i = 1; i <= cols(mnames); i++) {
        if (mnames[i] == "b") {
            bmat = st_matrix("_lf_mt_b")
            if (cols(bmat) == 4 & st_local("_lf_lc_dataset_kind") == "eia_state_panel") {
                cstripe = ("", "_cons" \ "", "ln_elec_mmbtu" \ "", "ln_summer_cap_mw" \ "", "thermal_derate_share")
                st_matrixcolstripe("_lf_mt_b", cstripe)
            }
            post_mat = "_lf_mt_b"
        }
        else if (mnames[i] == "b_hdd_cdd") {
            hmat = st_matrix("_lf_mt_b_hdd_cdd")
            if (cols(hmat) == 5) {
                cstripe = ("", "_cons" \ "", "hdd" \ "", "hdd_sq" \ "", "cdd" \ "", "cdd_sq")
                st_matrixcolstripe("_lf_mt_b_hdd_cdd", cstripe)
            }
            if (post_mat == "") {
                post_mat = "_lf_mt_b_hdd_cdd"
            }
        }
    }

    // Deduplicate scalar and matrix name lists while preserving order.
    us = J(1, 0, "")
    for (i = 1; i <= cols(snames); i++) {
        if (!any(us :== snames[i])) us = (us, snames[i])
    }
    um = J(1, 0, "")
    for (i = 1; i <= cols(mnames); i++) {
        if (!any(um :== mnames[i])) um = (um, mnames[i])
    }
    ul = J(1, 0, "")
    for (i = 1; i <= cols(lnames); i++) {
        if (!any(ul :== lnames[i])) ul = (ul, lnames[i])
    }

    st_local("_lf_snames", invtokens(us, " "))
    st_local("_lf_lnames", invtokens(ul, " "))
    st_local("_lf_mnames", invtokens(um, " "))
    st_local("_lf_post_b", post_mat)
}

end
