# Zero-extra-dependency R wrapper for the compiled Rust `loadfcst` CLI binary
# (crate `loadfcst-cli`).
#
# Marshals R `data.frame` / `data.table` inputs via `data.table::fwrite()`,
# invokes the compiled `loadfcst` binary via `system2()`, parses the returned
# RFC-8259 JSON in pure base R (zero `jsonlite` or external parser dependency),
# and returns a tidy `loadfcst_result` list containing numeric vectors and
# ready-to-use `data.frame` tables.
#
# Usage:
#   source("wrappers/r/loadfcst.R")
#   fit <- loadfcst(df, command = "estimate", threads = 4L)
#   fit$penalized_spline$response_curve
#   fit$cmip6_stress$impacts

# ---------------------------------------------------------------------------
# Binary discovery
# ---------------------------------------------------------------------------

.lf_is_executable <- function(path) {
  if (!is.character(path) || length(path) != 1L || !nzchar(path)) {
    return(FALSE)
  }
  if (!file.exists(path) || dir.exists(path)) {
    return(FALSE)
  }
  if (.Platform$OS.type == "windows") {
    return(TRUE)
  }
  isTRUE(file.access(path, mode = 1L) == 0L)
}

.lf_script_repo_root <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_path <- sub("^--file=", "", file_arg[1L])
    if (file.exists(script_path)) {
      script_dir <- dirname(normalizePath(script_path, winslash = "/", mustWork = FALSE))
      return(normalizePath(file.path(script_dir, "..", ".."), winslash = "/", mustWork = FALSE))
    }
  }
  ""
}

#' Locate the compiled Rust `loadfcst` binary (crate `loadfcst-cli`).
#'
#' Search order:
#'   1. Explicit `bin_path` argument.
#'   2. `LOADFCST_BIN` environment variable.
#'   3. `CARGO_TARGET_DIR/{release,debug}/loadfcst[.exe]`.
#'   4. Repository-relative and CWD-relative `target/{release,debug}/loadfcst[.exe]`.
#'   5. `PATH` lookup for `loadfcst` / `loadfcst-cli`.
loadfcst_find_binary <- function(bin_path = NULL) {
  if (!is.null(bin_path)) {
    p <- path.expand(as.character(bin_path)[1L])
    if (.lf_is_executable(p)) {
      return(normalizePath(p, winslash = "/", mustWork = TRUE))
    }
    stop("loadfcst binary not found or not executable: ", p, call. = FALSE)
  }

  env_bin <- Sys.getenv("LOADFCST_BIN", unset = "")
  if (nzchar(env_bin)) {
    p <- path.expand(env_bin)
    if (.lf_is_executable(p)) {
      return(normalizePath(p, winslash = "/", mustWork = TRUE))
    }
    stop("LOADFCST_BIN is set but not executable: ", p, call. = FALSE)
  }

  exe_names <- if (.Platform$OS.type == "windows") {
    c("loadfcst.exe", "loadfcst-cli.exe")
  } else {
    c("loadfcst", "loadfcst-cli")
  }

  candidates <- character(0L)
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    ct <- path.expand(cargo_target)
    for (prof in c("release", "debug")) {
      for (nm in exe_names) {
        candidates <- c(candidates, file.path(ct, prof, nm))
      }
    }
  }

  roots <- unique(c(.lf_script_repo_root(), getwd(), file.path(getwd(), ".."), file.path(getwd(), "..", "..")))
  roots <- roots[nzchar(roots)]
  for (rt in roots) {
    for (prof in c("release", "debug")) {
      for (nm in exe_names) {
        candidates <- c(candidates, file.path(rt, "target", prof, nm))
      }
    }
  }

  for (cand in candidates) {
    if (.lf_is_executable(cand)) {
      return(normalizePath(cand, winslash = "/", mustWork = TRUE))
    }
  }

  for (nm in c("loadfcst", "loadfcst-cli")) {
    found <- unname(Sys.which(nm))
    if (nzchar(found) && .lf_is_executable(found)) {
      return(normalizePath(found, winslash = "/", mustWork = TRUE))
    }
  }

  stop(
    "Compiled Rust binary `loadfcst` not found. Build it with ",
    "`cargo build --release --workspace` or set LOADFCST_BIN.",
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# Pure base-R RFC-8259 JSON parser (zero external package dependencies)
# ---------------------------------------------------------------------------

.lf_unescape_json_string <- function(tok) {
  inner <- substr(tok, 2L, nchar(tok) - 1L)
  if (!grepl("\\", inner, fixed = TRUE)) {
    return(inner)
  }
  chars <- strsplit(inner, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  out <- character(n)
  k <- 0L
  i <- 1L
  while (i <= n) {
    ch <- chars[i]
    if (ch == "\\" && i < n) {
      i <- i + 1L
      esc <- chars[i]
      k <- k + 1L
      if (esc == "\"") {
        out[k] <- "\""
      } else if (esc == "\\") {
        out[k] <- "\\"
      } else if (esc == "/") {
        out[k] <- "/"
      } else if (esc == "b") {
        out[k] <- "\b"
      } else if (esc == "f") {
        out[k] <- "\f"
      } else if (esc == "n") {
        out[k] <- "\n"
      } else if (esc == "r") {
        out[k] <- "\r"
      } else if (esc == "t") {
        out[k] <- "\t"
      } else if (esc == "u" && i + 4L <= n) {
        hex <- paste0(chars[(i + 1L):(i + 4L)], collapse = "")
        out[k] <- intToUtf8(strtoi(hex, base = 16L))
        i <- i + 4L
      } else {
        out[k] <- esc
      }
    } else {
      k <- k + 1L
      out[k] <- ch
    }
    i <- i + 1L
  }
  paste0(out[seq_len(k)], collapse = "")
}

.lf_is_scalar_atomic <- function(x) {
  is.null(x) || (is.atomic(x) && length(x) == 1L)
}

.lf_simplify_array <- function(items) {
  m <- length(items)
  if (m == 0L) {
    return(numeric(0L))
  }
  non_null <- Filter(Negate(is.null), items)
  if (length(non_null) > 0L) {
    if (all(vapply(non_null, function(x) is.numeric(x) && length(x) == 1L, logical(1L)))) {
      return(vapply(items, function(x) if (is.null(x)) NA_real_ else as.numeric(x), numeric(1L)))
    }
    if (all(vapply(non_null, function(x) is.logical(x) && length(x) == 1L, logical(1L)))) {
      return(vapply(items, function(x) if (is.null(x)) NA else as.logical(x), logical(1L)))
    }
    if (all(vapply(non_null, function(x) is.character(x) && length(x) == 1L, logical(1L)))) {
      return(vapply(items, function(x) if (is.null(x)) NA_character_ else as.character(x), character(1L)))
    }
  }
  # Simplify arrays of homogeneous scalar-valued objects into a tidy data.frame.
  all_named_lists <- all(vapply(items, function(x) {
    is.list(x) && !is.data.frame(x) && !is.null(names(x)) && length(x) > 0L
  }, logical(1L)))
  if (all_named_lists) {
    keys <- names(items[[1L]])
    same_keys <- all(vapply(items, function(x) identical(names(x), keys), logical(1L)))
    if (same_keys) {
      all_scalar_cols <- all(vapply(items, function(row) {
        all(vapply(row, .lf_is_scalar_atomic, logical(1L)))
      }, logical(1L)))
      if (all_scalar_cols) {
        cols <- vector("list", length(keys))
        names(cols) <- keys
        for (col_name in keys) {
          raw_col <- lapply(items, `[[`, col_name)
          non_null <- Filter(Negate(is.null), raw_col)
          if (length(non_null) == 0L) {
            cols[[col_name]] <- rep(NA, m)
          } else if (all(vapply(non_null, is.logical, logical(1L)))) {
            cols[[col_name]] <- vapply(raw_col, function(v) if (is.null(v)) NA else as.logical(v), logical(1L))
          } else if (all(vapply(non_null, is.numeric, logical(1L)))) {
            cols[[col_name]] <- vapply(raw_col, function(v) if (is.null(v)) NA_real_ else as.numeric(v), numeric(1L))
          } else {
            cols[[col_name]] <- vapply(raw_col, function(v) if (is.null(v)) NA_character_ else as.character(v), character(1L))
          }
        }
        return(as.data.frame(cols, stringsAsFactors = FALSE, check.names = FALSE, row.names = NULL))
      }
    }
  }
  items
}

.lf_from_json_text <- function(txt) {
  pattern <- paste0(
    '"(?:[^"\\\\]|\\\\.)*"|',
    '-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|',
    'true|false|null|',
    '[{}\\[\\]:,]'
  )
  matches <- gregexpr(pattern, txt, perl = TRUE)
  tokens <- regmatches(txt, matches)[[1L]]
  n_tok <- length(tokens)
  if (n_tok == 0L) {
    stop("Empty JSON output from loadfcst", call. = FALSE)
  }

  state <- new.env(parent = emptyenv())
  state$i <- 1L

  parse_value <- function() {
    if (state$i > n_tok) {
      stop("Unexpected end of JSON stream", call. = FALSE)
    }
    tok <- tokens[state$i]
    state$i <- state$i + 1L

    if (tok == "{") {
      obj <- list()
      if (state$i <= n_tok && tokens[state$i] == "}") {
        state$i <- state$i + 1L
        return(obj)
      }
      repeat {
        if (state$i > n_tok) stop("Unterminated JSON object", call. = FALSE)
        key_tok <- tokens[state$i]
        state$i <- state$i + 1L
        if (substr(key_tok, 1L, 1L) != "\"") {
          stop("Expected JSON object key string, got: ", key_tok, call. = FALSE)
        }
        key <- .lf_unescape_json_string(key_tok)
        if (state$i > n_tok || tokens[state$i] != ":") {
          stop("Expected ':' after JSON key: ", key, call. = FALSE)
        }
        state$i <- state$i + 1L
        val <- parse_value()
        obj[key] <- list(val)
        if (state$i > n_tok) stop("Unterminated JSON object", call. = FALSE)
        sep <- tokens[state$i]
        state$i <- state$i + 1L
        if (sep == "}") break
        if (sep != ",") stop("Expected ',' or '}' in JSON object, got: ", sep, call. = FALSE)
      }
      return(obj)
    }

    if (tok == "[") {
      items <- list()
      idx <- 0L
      if (state$i <= n_tok && tokens[state$i] == "]") {
        state$i <- state$i + 1L
        return(numeric(0L))
      }
      repeat {
        idx <- idx + 1L
        items[idx] <- list(parse_value())
        if (state$i > n_tok) stop("Unterminated JSON array", call. = FALSE)
        sep <- tokens[state$i]
        state$i <- state$i + 1L
        if (sep == "]") break
        if (sep != ",") stop("Expected ',' or ']' in JSON array, got: ", sep, call. = FALSE)
      }
      return(.lf_simplify_array(items))
    }

    if (substr(tok, 1L, 1L) == "\"") {
      return(.lf_unescape_json_string(tok))
    }
    if (tok == "true") return(TRUE)
    if (tok == "false") return(FALSE)
    if (tok == "null") return(NULL)
    num <- suppressWarnings(as.numeric(tok))
    if (is.na(num)) {
      stop("Unexpected JSON token: ", tok, call. = FALSE)
    }
    num
  }

  result <- parse_value()
  if (state$i <= n_tok) {
    stop("Trailing tokens after JSON document starting at: ", tokens[state$i], call. = FALSE)
  }
  result
}

.lf_from_json_file <- function(path) {
  txt <- paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  .lf_from_json_text(txt)
}

# ---------------------------------------------------------------------------
# Tidy post-processing into idiomatic R data.frames
# ---------------------------------------------------------------------------

.lf_attach_tidy_tables <- function(res) {
  if (!is.list(res)) {
    return(res)
  }

  # Hourly `estimate`: attach tidy coefficient and headline summary data.frames.
  if (identical(res$command, "estimate") && identical(res$dataset_kind, "hourly_load_temp")) {
    if (is.list(res$tao_hong) && length(res$tao_hong$coefficients) > 0L) {
      th <- res$tao_hong
      k <- length(th$coefficients)
      se_ols <- if (length(th$std_errors_ols) == k) th$std_errors_ols else rep(NA_real_, k)
      se_hac <- if (length(th$std_errors_hac) == k) th$std_errors_hac else rep(NA_real_, k)
      res$tao_hong$coef_table <- data.frame(
        index = seq_len(k),
        estimate = th$coefficients,
        se_ols = se_ols,
        se_hac = se_hac,
        t_hac = ifelse(is.finite(se_hac) & se_hac > 0, th$coefficients / se_hac, NA_real_),
        stringsAsFactors = FALSE
      )
    }
    if (is.list(res$hdd_cdd) && length(res$hdd_cdd$coefficients) == 5L) {
      hc <- res$hdd_cdd
      se_hac <- if (length(hc$std_errors_hac) == 5L) hc$std_errors_hac else rep(NA_real_, 5L)
      res$hdd_cdd$coef_table <- data.frame(
        term = c("intercept", "hdd", "hdd_sq", "cdd", "cdd_sq"),
        estimate = hc$coefficients,
        se_hac = se_hac,
        t_hac = ifelse(is.finite(se_hac) & se_hac > 0, hc$coefficients / se_hac, NA_real_),
        stringsAsFactors = FALSE
      )
    }
    res$summary <- data.frame(
      dataset_kind = res$dataset_kind,
      n_obs = as.integer(res$n_obs),
      tao_hong_r2 = res$tao_hong$r_squared,
      tao_hong_rmse = res$tao_hong$rmse,
      tao_hong_mape_pct = res$tao_hong$mape_pct,
      spline_lambda = res$penalized_spline$lambda,
      spline_edf = res$penalized_spline$edf_total,
      hdd_slope = res$hdd_cdd$hdd_slope,
      cdd_slope = res$hdd_cdd$cdd_slope,
      baseline_peak_mw = res$cmip6_stress$baseline_peak_mw,
      elapsed_ms = res$elapsed_ms,
      stringsAsFactors = FALSE
    )
  }

  # EIA State Panel `estimate`: attach tidy coefficient and quantile tables.
  if (identical(res$command, "estimate") && identical(res$dataset_kind, "eia_state_panel")) {
    terms <- c("intercept", "ln_elec_mmbtu", "ln_summer_cap_mw", "thermal_derate_share")
    if (length(res$coefficients) == length(terms)) {
      res$coef_table <- data.frame(
        term = terms,
        estimate = res$coefficients,
        se_ols = res$std_errors_ols,
        se_hac_l4 = res$std_errors_hac_l4,
        se_driscoll_kraay_l2 = res$std_errors_driscoll_kraay_l2,
        se_cluster_state = res$std_errors_cluster_state,
        stringsAsFactors = FALSE
      )
    }
    if (is.list(res$quantiles) && length(res$quantiles) > 0L && is.list(res$quantiles[[1L]])) {
      q_rows <- lapply(res$quantiles, function(q) {
        coefs <- as.numeric(q$coefficients)
        row_df <- data.frame(
          quantile = as.numeric(q$quantile),
          pinball_loss = as.numeric(q$pinball_loss),
          stringsAsFactors = FALSE
        )
        for (j in seq_along(coefs)) {
          col_nm <- if (j <= length(terms)) paste0("b_", terms[j]) else paste0("b_", j)
          row_df[[col_nm]] <- coefs[j]
        }
        row_df
      })
      res$quantiles_table <- do.call(rbind, q_rows)
      row.names(res$quantiles_table) <- NULL
    }
    res$summary <- data.frame(
      dataset_kind = res$dataset_kind,
      n_obs = as.integer(res$n_obs),
      r_squared = res$r_squared,
      rss = res$rss,
      aic = res$aic,
      bic = res$bic,
      mean_pinball_loss = res$mean_pinball_loss,
      elapsed_ms = res$elapsed_ms,
      stringsAsFactors = FALSE
    )
  }

  structure(res, class = c("loadfcst_result", "list"))
}

#' Print method for `loadfcst_result` objects.
print.loadfcst_result <- function(x, ...) {
  hdr <- if (!is.null(x$command)) {
    paste0("<loadfcst_result: ", x$command,
           if (!is.null(x$dataset_kind)) paste0(" [", x$dataset_kind, "]") else "", ">")
  } else if (!is.null(x$model)) {
    paste0("<loadfcst_result: ", x$model, ">")
  } else {
    "<loadfcst_result>"
  }
  cat(hdr, "\n", sep = "")
  if (!is.null(x$summary) && is.data.frame(x$summary)) {
    print(x$summary, row.names = FALSE)
  } else {
    scalars <- Filter(function(v) is.atomic(v) && length(v) == 1L, x)
    if (length(scalars) > 0L) {
      print(as.data.frame(scalars, stringsAsFactors = FALSE), row.names = FALSE)
    }
  }
  invisible(x)
}

# ---------------------------------------------------------------------------
# Main CLI wrapper using data.table::fwrite()
# ---------------------------------------------------------------------------

.LF_JSON_FLAG_COMMANDS <- c(
  "info", "demo", "tao-hong", "spline", "temp-bins",
  "hdd-cdd", "dshw", "quantile", "climate-stress", "backtest"
)

#' Call the compiled Rust `loadfcst` binary from R with `data.table::fwrite()`.
#'
#' @param data Optional input: a `data.frame`, `data.table`, `matrix`, or path
#'   to an existing CSV file. Omit when using `synthetic` or `command = "info"`.
#' @param command CLI subcommand (`"estimate"`, `"tao-hong"`, `"spline"`,
#'   `"temp-bins"`, `"hdd-cdd"`, `"dshw"`, `"quantile"`, `"climate-stress"`,
#'   `"backtest"`, `"parity"`, `"bench"`, `"demo"`, or `"info"`).
#' @param threads Worker thread count for `std::thread::scope` (`0L` = auto).
#' @param synthetic Optional integer length of synthetic hourly series.
#' @param extra_args Optional character vector of additional CLI flags.
#' @param bin_path Optional explicit path to the compiled `loadfcst` binary.
#' @return A tidy `loadfcst_result` list containing numeric vectors and `data.frame`s.
loadfcst <- function(data = NULL,
                     command = "estimate",
                     threads = 0L,
                     synthetic = NULL,
                     extra_args = character(0L),
                     bin_path = NULL) {
  bin <- loadfcst_find_binary(bin_path)
  if (!is.null(data) && !is.null(synthetic)) {
    stop("Specify either `data` or `synthetic`, not both.", call. = FALSE)
  }

  input_csv <- NULL
  if (!is.null(data)) {
    if (is.character(data) && length(data) == 1L) {
      input_csv <- path.expand(data)
      if (!file.exists(input_csv)) {
        stop("Input CSV file not found: ", input_csv, call. = FALSE)
      }
    } else if (is.data.frame(data) || is.matrix(data)) {
      if (!requireNamespace("data.table", quietly = TRUE)) {
        stop(
          "Package `data.table` is required to marshal in-memory R tables via data.table::fwrite().",
          call. = FALSE
        )
      }
      df <- if (is.matrix(data)) as.data.frame(data) else data
      tmp_csv <- tempfile(pattern = "loadfcst_in_", fileext = ".csv")
      on.exit(unlink(tmp_csv), add = TRUE)
      data.table::fwrite(df, file = tmp_csv, sep = ",", logical01 = TRUE)
      input_csv <- tmp_csv
    } else {
      stop(
        "`data` must be a data.frame, data.table, matrix, or single CSV file path.",
        call. = FALSE
      )
    }
  }

  out_json <- tempfile(pattern = "loadfcst_out_", fileext = ".json")
  on.exit(unlink(out_json), add = TRUE)

  cli_args <- c(as.character(command)[1L])
  if (!is.null(input_csv)) {
    cli_args <- c(cli_args, "--input", input_csv)
  } else if (!is.null(synthetic)) {
    cli_args <- c(cli_args, "--synthetic", as.character(as.integer(synthetic)))
  }
  if (!identical(command, "info")) {
    cli_args <- c(cli_args, "--threads", as.character(as.integer(threads)))
  }
  if (length(extra_args) > 0L) {
    cli_args <- c(cli_args, as.character(extra_args))
  }
  if (command %in% .LF_JSON_FLAG_COMMANDS) {
    cli_args <- c(cli_args, "--json")
  }
  cli_args <- c(cli_args, "--output", out_json)

  output <- suppressWarnings(system2(bin, args = cli_args, stdout = TRUE, stderr = TRUE))
  status <- attr(output, "status")
  if (!is.null(status) && status != 0L) {
    stop(
      sprintf("loadfcst %s failed (exit %d):\n%s", command, status, paste(output, collapse = "\n")),
      call. = FALSE
    )
  }
  if (!file.exists(out_json)) {
    stop("loadfcst exited cleanly but did not write JSON output: ", out_json, call. = FALSE)
  }

  parsed <- .lf_from_json_file(out_json)
  .lf_attach_tidy_tables(parsed)
}

# ---------------------------------------------------------------------------
# Ergonomic subcommand helpers
# ---------------------------------------------------------------------------

loadfcst_info <- function(bin_path = NULL) {
  loadfcst(command = "info", bin_path = bin_path)
}

loadfcst_estimate <- function(data = NULL, threads = 0L, synthetic = NULL, bin_path = NULL) {
  loadfcst(data = data, command = "estimate", threads = threads, synthetic = synthetic, bin_path = bin_path)
}

loadfcst_parity <- function(data = NULL, threads = 0L, synthetic = NULL, bin_path = NULL) {
  loadfcst(data = data, command = "parity", threads = threads, synthetic = synthetic, bin_path = bin_path)
}

loadfcst_tao_hong <- function(data = NULL, lag_hours = 0L, ma_days = 0L,
                              threads = 0L, synthetic = NULL, bin_path = NULL) {
  loadfcst(
    data = data,
    command = "tao-hong",
    threads = threads,
    synthetic = synthetic,
    extra_args = c("--lag-hours", as.integer(lag_hours), "--ma-days", as.integer(ma_days)),
    bin_path = bin_path
  )
}

loadfcst_spline <- function(data = NULL, knots = 8L, threads = 0L,
                            synthetic = NULL, bin_path = NULL) {
  loadfcst(
    data = data,
    command = "spline",
    threads = threads,
    synthetic = synthetic,
    extra_args = c("--knots", as.integer(knots)),
    bin_path = bin_path
  )
}

loadfcst_temp_bins <- function(data = NULL, threads = 0L, synthetic = NULL, bin_path = NULL) {
  loadfcst(data = data, command = "temp-bins", threads = threads, synthetic = synthetic, bin_path = bin_path)
}

loadfcst_hdd_cdd <- function(data = NULL, threads = 0L, synthetic = NULL, bin_path = NULL) {
  loadfcst(data = data, command = "hdd-cdd", threads = threads, synthetic = synthetic, bin_path = bin_path)
}

loadfcst_dshw <- function(data = NULL, horizon = 24L, threads = 0L,
                          synthetic = NULL, bin_path = NULL) {
  loadfcst(
    data = data,
    command = "dshw",
    threads = threads,
    synthetic = synthetic,
    extra_args = c("--horizon", as.integer(horizon)),
    bin_path = bin_path
  )
}

loadfcst_quantile <- function(data = NULL, threads = 0L, synthetic = NULL, bin_path = NULL) {
  loadfcst(data = data, command = "quantile", threads = threads, synthetic = synthetic, bin_path = bin_path)
}

loadfcst_climate_stress <- function(data = NULL, scenarios = 3L, threads = 0L,
                                    synthetic = NULL, bin_path = NULL) {
  loadfcst(
    data = data,
    command = "climate-stress",
    threads = threads,
    synthetic = synthetic,
    extra_args = c("--scenarios", as.integer(scenarios)),
    bin_path = bin_path
  )
}

loadfcst_backtest <- function(data = NULL, folds = 30L, horizon = 24L,
                              threads = 0L, synthetic = NULL, bin_path = NULL) {
  loadfcst(
    data = data,
    command = "backtest",
    threads = threads,
    synthetic = synthetic,
    extra_args = c("--folds", as.integer(folds), "--horizon", as.integer(horizon)),
    bin_path = bin_path
  )
}

# ---------------------------------------------------------------------------
# Runnable example when invoked directly via `Rscript wrappers/r/loadfcst.R`
# ---------------------------------------------------------------------------

if (sys.nframe() == 0L) {
  meta <- loadfcst_info()
  cat(sprintf(
    "loadfcst v%s (%d external crates, %d CPUs)\n",
    meta$version, as.integer(meta$external_dependencies), as.integer(meta$available_threads)
  ))

  # In-memory data.frame marshaled via data.table::fwrite()
  n <- 720L
  idx <- seq.int(0L, n - 1L)
  hours <- idx %% 24L
  temp_c <- 12.0 + 6.0 * sin(2 * pi * hours / 24) + 4.0 * cos(2 * pi * idx / 720)
  load_mw <- 12000 + 40 * pmax(0, 18.3333 - temp_c) + 55 * pmax(0, temp_c - 18.3333) +
    600 * sin(2 * pi * (hours - 8) / 24)
  df <- data.frame(
    time_index = idx + 1L,
    year = rep(2024L, n),
    month = rep(1L, n),
    day = (idx %/% 24L) + 1L,
    day_of_week = (idx %/% 24L) %% 7L,
    hour = hours,
    is_holiday = rep(0L, n),
    load_mw = load_mw,
    temp_c = temp_c
  )

  fit <- loadfcst_estimate(df, threads = 2L)
  print(fit)
  cat("\nCMIP6 Stress Impacts (tidy data.frame):\n")
  print(fit$cmip6_stress$impacts[, c("scenario", "delta_energy_pct", "delta_peak_mw", "exceedance_hours")],
        row.names = FALSE)
}
