### Predicting todays mlb winners ###

library(dplyr)
library(httr)
library(jsonlite)
library(tidyr)
library(lubridate)
library(purrr)
library(xgboost)
library(furrr)

plan(multisession, workers = 6)


##### mlb h2h gbm training using team runs and starting pitchers data
## get mlb team data for 2025 so far
get_schedule <- function(start_date, end_date = start_date){
  # If no end_date is provided, use start_date for a single day query
  if (is.null(end_date)) {
    end_date <- start_date
  }
  
  # Construct URL to get schedule for the date range
  schedule_url <- paste0("https://statsapi.mlb.com/api/v1/schedule?sportId=1&hydrate=probablePitcher&startDate=", start_date, "&endDate=", end_date)
  
  # Fetch schedule data
  schedule_resp <- GET(schedule_url)
  
  # Parse the JSON content
  schedule_data <- content(schedule_resp, "parsed", simplifyVector = TRUE)
  games <- schedule_data$dates$games
  b1 <- bind_rows(games) %>%
    filter(officialDate < Sys.Date()+1,
           gameType == 'R',
           status$detailedState %in% c('Final','Scheduled', 'Pre-Game')
    )
}
s25 <- get_schedule('2025-01-01','2025-09-30')
flattened_s25 <- s25 %>%
  # Unnest the 'status' column
  unnest_wider(status, names_sep = "_") %>%
  # Unnest the 'teams' column
  unnest_wider(teams, names_sep = "_") %>%
  # Unnest the 'teams_away' column
  unnest_wider(teams_away, names_sep = "_") %>%
  # Unnest the 'teams_away_leagueRecord' column
  unnest_wider(teams_away_leagueRecord, names_sep = "_") %>%
  # Unnest the 'teams_away_team' column
  unnest_wider(teams_away_team, names_sep = "_") %>%
  unnest_wider(teams_away_probablePitcher, names_sep = "_") %>%
  unnest_wider(teams_home, names_sep = "_") %>%
  unnest_wider(teams_home_leagueRecord, names_sep = "_") %>%
  unnest_wider(teams_home_team, names_sep = "_") %>%
  unnest_wider(teams_home_probablePitcher, names_sep = "_") %>%
  unnest_wider(venue, names_sep = "_") %>%
  mutate(teams_home_score = ifelse(status_detailedState == 'Pre-Game',
                                   NA,
                                   teams_home_score),
         teams_away_score = ifelse(status_detailedState == 'Pre-Game',
                                   NA,
                                   teams_away_score)
  )

get_pitcher_stats_for_game <- function(player_id, date_now= as.character(Sys.Date()), season=2025) {
  # Get the player's game log for the season
  p_id = player_id
  if (is.na(player_id)) {
    player_id = 547179 # michael lorenzen - league average mlb pitcher
  }
  
  max_date <- as.character(as.Date(date_now))
  
  url <- sprintf("https://statsapi.mlb.com/api/v1/people/%s/stats?stats=gameLog&season=%s", player_id, season)
  res <- GET(url)
  content <- content(res, as = "text", encoding = "UTF-8")
  stats <- fromJSON(content)
  
  # Extract the game logs
  game_logs <- stats$stats$splits[[1]]
  if (is.null(game_logs)){ 
    print("No game logs found for this player/season.")
    player_id = 547179
    
    max_date <- as.character(as.Date(date_now))
    
    url <- sprintf("https://statsapi.mlb.com/api/v1/people/%s/stats?stats=gameLog&season=%s", player_id, season)
    res <- GET(url)
    content <- content(res, as = "text", encoding = "UTF-8")
    stats <- fromJSON(content)
    game_logs <- stats$stats$splits[[1]]
  }
  
  # Filter out games >= game_pk
  #game_logs <- game_logs %>%
  #  filter((date) <= (max_date))
  
  # Combine all stats up until the given game
  # Example: Summing inningsPitched, strikeOuts, etc.
  # You may want to select only relevant columns
  summarized <- game_logs %>% 
    summarise(
      games = n(),
      cum_hits = sum(as.numeric(stat$hits)),
      cum_ab = sum(as.numeric(stat$atBats)),
      cum_bf = sum(as.numeric(stat$battersFaced)),
      cum_bb = sum(as.numeric(stat$baseOnBalls)),
      cum_hpb = sum(as.numeric(stat$hitByPitch)),
      cum_so = sum(as.numeric(stat$strikeOuts)),
      cum_hr = sum(as.numeric(stat$homeRuns)),
      cum_inn = sum(floor(as.numeric(stat$inningsPitched)) + as.numeric(stat$inningsPitched) %%1 *3.3),
      cum_era = sum(as.numeric(stat$earnedRuns)) / (cum_inn / 9),
      fip = ((13 * cum_hr) + (3 * (cum_bb + cum_hpb))- (2 * cum_so)) / (cum_inn) +3.1,
      avg = cum_hits / cum_ab,
      whip = (cum_bb + cum_hits) / (cum_inn),
      wlk_per_9 = cum_bb/(cum_inn/9),
      avg_mean = mean(as.numeric(stat$avg)),
      obp = mean(as.numeric(stat$obp)),
      slg = mean(as.numeric(stat$slg)),
      era = mean(as.numeric(stat$era), na.rm = T),
      whip_mean = mean(as.numeric(stat$whip), na.rm = T),
      stk_pct_mean = mean(as.numeric(stat$strikePercentage))
      # Add other stats as needed
    )
  
  min_date <- min(game_logs$date, na.rm = TRUE)
  if (is.na(min_date)) {
    min_date <- as.character(as.Date(date_now)-1)
  }
  
  advanced_url <- paste0("https://baseballsavant.mlb.com/statcast_search/csv?all=true&hfPT=&hfAB=&hfBBT=&hfPR=&hfZ=&stadium=&hfBBL=&hfNewZones=&hfGT=R%7CPO%7CS%7C&hfC&hfSea=",
                         season,
                         "%7C&hfSit=&hfOuts=&opponent=&pitcher_throws=&batter_stands=&hfSA=&player_type=pitcher&hfInfield=&team=&position=&hfOutfield=&hfRO=&home_road=&pitchers_lookup%5B%5D=",
                         player_id, "&game_date_gt=", min_date, "&game_date_lt=", max_date, 
                         "&hfFlag=&hfPull=&metric_1=&hfInn=&min_pitches=0&min_results=0&group_by=name&sort_col=pitches&player_event_sort=h_launch_speed&sort_order=desc&min_abs=0&type=details")
  #d_req_func <- function(url) {
  #  request(url) |>
  #    req_throttle(55/60) |>
  #    req_progress() 
  #}
  #
  #r1_reqs <- lapply(advanced_url, d_req_func)
  #r1_req <- Filter(Negate(is.null), r1_reqs)
  
  advanced_res <- GET(advanced_url)
  advanced_content <- content(advanced_res, "text", encoding = "UTF-8")
  advanced_data <- read.csv(text = advanced_content, stringsAsFactors = FALSE)
  
  #need to summarise advanced data and join to summarized
  advanced_summarized <- advanced_data %>%
    dplyr::select(game_pk, launch_speed, woba_value, estimated_ba_using_speedangle, 
                  estimated_woba_using_speedangle, estimated_slg_using_speedangle) %>%
    na.omit() %>%
    #group_by(game_pk) %>%
    summarise(
      player_id= p_id,
      avg_launch_speed = mean(as.numeric(launch_speed)),
      avg_exit_velocity = mean(as.numeric(launch_speed)),
      avg_woba = mean(as.numeric(woba_value)),
      avg_est_ba = mean(as.numeric(estimated_ba_using_speedangle)),
      avg_est_woba = mean(as.numeric(estimated_woba_using_speedangle)),
      avg_est_slg = mean(as.numeric(estimated_slg_using_speedangle)),
      .groups = "keep"
      # Add other advanced stats as needed
    ) %>%
    unique() %>%
    ungroup() %>%
    summarise(
      player_id,
      avg_launch_speed = cummean(avg_launch_speed),
      avg_exit_velocity = cummean(avg_exit_velocity),
      avg_woba = cummean(avg_woba),
      avg_est_ba = cummean(avg_est_ba),
      avg_est_woba = cummean(avg_est_woba),
      avg_est_slg = cummean(avg_est_slg),
      .groups = "keep"
    ) %>% unique()
  
  if (nrow(summarized)== nrow(advanced_summarized)) {
    xx <- cbind(summarized, advanced_summarized)
  } else {
    nrows_keep <- min(nrow(summarized), nrow(advanced_summarized))
    summarized <- summarized[1:nrows_keep, ]
    advanced_summarized <- advanced_summarized[1:nrows_keep, ]
    xx <- cbind(summarized, advanced_summarized)
  }
  
  return(xx)
}


get_pitcher_stats_until_game <- function(player_id, date_now= as.character(Sys.Date()), season=2025) {
  # Get the player's game log for the season
  if (is.na(player_id)) {
    player_id = 547179 # michael lorenzen - league average mlb pitcher
  }
  
  max_date <- as.character(as.Date(date_now))
  
  url <- sprintf("https://statsapi.mlb.com/api/v1/people/%s/stats?stats=gameLog&season=%s", player_id, season)
  res <- GET(url)
  content <- content(res, as = "text", encoding = "UTF-8")
  stats <- fromJSON(content)
  
  # Extract the game logs
  game_logs <- stats$stats$splits[[1]]
  if (is.null(game_logs)) stop("No game logs found for this player/season.")
  
  # Filter out games >= game_pk
  #game_logs <- game_logs %>%
  #  filter((date) <= (max_date))
  
  # Combine all stats up until the given game
  # Example: Summing inningsPitched, strikeOuts, etc.
  # You may want to select only relevant columns
  summarized <- game_logs %>% 
    summarise(
      games = n(),
      cum_hits = cumsum(as.numeric(stat$hits)),
      cum_ab = cumsum(as.numeric(stat$atBats)),
      cum_bf = cumsum(as.numeric(stat$battersFaced)),
      cum_bb = cumsum(as.numeric(stat$baseOnBalls)),
      cum_hpb = cumsum(as.numeric(stat$hitByPitch)),
      cum_so = cumsum(as.numeric(stat$strikeOuts)),
      cum_hr = cumsum(as.numeric(stat$homeRuns)),
      cum_inn = cumsum(floor(as.numeric(stat$inningsPitched)) + as.numeric(stat$inningsPitched) %%1 *3.3),
      cum_era = cumsum(as.numeric(stat$earnedRuns)) / (cum_inn / 9),
      fip = ((13 * cum_hr) + (3 * (cum_bb + cum_hpb))- (2 * cum_so)) / (cum_inn) +3.1,
      avg = cum_hits / cum_ab,
      whip = (cum_bb + cum_hits) / (cum_inn),
      wlk_per_9 = cum_bb/(cum_inn/9),
      avg_mean = cummean(as.numeric(stat$avg)),
      obp = cummean(as.numeric(stat$obp)),
      slg = cummean(as.numeric(stat$slg)),
      era = cummean(as.numeric(stat$era)),
      whip_mean = cummean(as.numeric(stat$whip)),
      stk_pct_mean = cummean(as.numeric(stat$strikePercentage))
      # Add other stats as needed
    )
  
  min_date <- min(game_logs$date, na.rm = TRUE)
  if (is.na(min_date)) {
    min_date <- as.character(as.Date(date_now)-1)
  }
  
  advanced_url <- paste0("https://baseballsavant.mlb.com/statcast_search/csv?all=true&hfPT=&hfAB=&hfBBT=&hfPR=&hfZ=&stadium=&hfBBL=&hfNewZones=&hfGT=R%7CPO%7CS%7C&hfC&hfSea=",
                         season,
                         "%7C&hfSit=&hfOuts=&opponent=&pitcher_throws=&batter_stands=&hfSA=&player_type=pitcher&hfInfield=&team=&position=&hfOutfield=&hfRO=&home_road=&pitchers_lookup%5B%5D=",
                         player_id, "&game_date_gt=", min_date, "&game_date_lt=", max_date, 
                         "&hfFlag=&hfPull=&metric_1=&hfInn=&min_pitches=0&min_results=0&group_by=name&sort_col=pitches&player_event_sort=h_launch_speed&sort_order=desc&min_abs=0&type=details")
  #d_req_func <- function(url) {
  #  request(url) |>
  #    req_throttle(55/60) |>
  #    req_progress() 
  #}
  #
  #r1_reqs <- lapply(advanced_url, d_req_func)
  #r1_req <- Filter(Negate(is.null), r1_reqs)
  
  advanced_res <- GET(advanced_url)
  advanced_content <- content(advanced_res, "text", encoding = "UTF-8")
  advanced_data <- read.csv(text = advanced_content, stringsAsFactors = FALSE)
  
  #need to summarise advanced data and join to summarized
  advanced_summarized <- advanced_data %>%
    dplyr::select(game_pk, launch_speed, woba_value, estimated_ba_using_speedangle, 
                  estimated_woba_using_speedangle, estimated_slg_using_speedangle) %>%
    na.omit() %>%
    group_by(game_pk) %>%
    summarise(
      player_id,
      game_pk,
      avg_launch_speed = mean(as.numeric(launch_speed)),
      avg_exit_velocity = mean(as.numeric(launch_speed)),
      avg_woba = mean(as.numeric(woba_value)),
      avg_est_ba = mean(as.numeric(estimated_ba_using_speedangle)),
      avg_est_woba = mean(as.numeric(estimated_woba_using_speedangle)),
      avg_est_slg = mean(as.numeric(estimated_slg_using_speedangle)),
      .groups = "keep"
      # Add other advanced stats as needed
    ) %>%
    unique() %>%
    ungroup() %>%
    summarise(
      player_id,
      game_pk = game_pk,
      avg_launch_speed = cummean(avg_launch_speed),
      avg_exit_velocity = cummean(avg_exit_velocity),
      avg_woba = cummean(avg_woba),
      avg_est_ba = cummean(avg_est_ba),
      avg_est_woba = cummean(avg_est_woba),
      avg_est_slg = cummean(avg_est_slg),
      .groups = "keep"
    ) %>% unique()
  
  if (nrow(summarized)== nrow(advanced_summarized)) {
    xx <- cbind(summarized, advanced_summarized)
  } else {
    nrows_keep <- min(nrow(summarized), nrow(advanced_summarized))
    summarized <- summarized[1:nrows_keep, ]
    advanced_summarized <- advanced_summarized[1:nrows_keep, ]
    xx <- cbind(summarized, advanced_summarized)
  }
  
  return(xx)
}

# Example usage:
#player_id <- "605151"  # Example: Jacob deGrom
#game_pk <- "632891"
#season <- "2025"
#get_pitcher_stats_until_game(player_id, game_pk, season)

#%>%
#mutate(gameDate = as.POSIXct(gameDate, format = "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")) %>%
#mutate(gameDate = format(gameDate, "%Y-%m-%d %H"))

# Create the "away" team dataframe
away_df_25 <- flattened_s25 %>%
  dplyr::select(
    gamePk, gameDate, 
    team_name = teams_away_team_name,
    team_id = teams_away_team_id,
    runs_scored = teams_away_score,
    runs_against = teams_home_score,
    leagueRecord_pct = teams_away_leagueRecord_pct,
    isWinner = teams_away_isWinner,
    pitcher_id = teams_away_probablePitcher_id,
    pitcher_name = teams_away_probablePitcher_fullName
  )

# Create the "home" team dataframe
home_df_25 <- flattened_s25 %>%
  dplyr::select(
    gamePk, gameDate, 
    team_name = teams_home_team_name,
    team_id = teams_home_team_id,
    runs_scored = teams_home_score,
    runs_against = teams_away_score,
    leagueRecord_pct = teams_home_leagueRecord_pct,
    isWinner = teams_home_isWinner,
    pitcher_id = teams_away_probablePitcher_id,
    pitcher_name = teams_away_probablePitcher_fullName
  )
# Set the exponent for the Pythagorean expectation
#calculated previously
p <- 1.77

# Combine both dataframes
combined_df_25 <- bind_rows(away_df_25, home_df_25) %>%
  mutate(
    result = ifelse(isWinner, "Win", "Loss"),
    leagueRecord_pct = as.numeric(leagueRecord_pct)  # Convert to numeric for sorting or analysis
  ) %>%
  arrange(team_name, gameDate) %>%
  group_by(team_name, year(gameDate)) %>%
  mutate(game = row_number(),
         season_runs_scored = cumsum(runs_scored),
         season_runs_against = cumsum(runs_against),
         lag_runs_scored = lag(cumsum(runs_scored),1),
         lag_runs_against = lag(cumsum(runs_against),1),
         lag_record_pct = lag(leagueRecord_pct, 1),
         wins = cumsum(ifelse(isWinner, 1, 0)),
         losses = cumsum(ifelse(isWinner, 0, 1)),
         calc_win_pct = lag_runs_scored^p/
           (lag_runs_scored^p + lag_runs_against^p),
         run_diff = runs_scored - runs_against,
         season_run_diff = lag(cumsum(run_diff),1)
  ) %>%
  tidyr::fill(calc_win_pct, .direction= c("downup")) %>%
  ungroup()


check_25 <- flattened_s25 %>%
  left_join(
    combined_df_25 %>% 
      dplyr::select(gamePk, gameDate, team_name, team_id, away_win_calc = calc_win_pct, away_games=game, away_run_diff = season_run_diff, away_runs_scored = lag_runs_scored, away_runs_allowed = lag_runs_against),
    by = c("gamePk", "gameDate", "teams_away_team_name" = "team_name", "teams_away_team_id" = "team_id")
  ) %>%
  left_join(
    combined_df_25 %>% 
      dplyr::select(gamePk, gameDate, team_name, team_id, home_win_calc = calc_win_pct, home_games=game, home_run_diff = season_run_diff, home_runs_scored = lag_runs_scored, home_runs_allowed = lag_runs_against),
    by = c("gamePk", "gameDate", "teams_home_team_name" = "team_name", "teams_home_team_id" = "team_id")
  ) %>%
  mutate(home_win_calc = home_win_calc*1.08,
         home_wins = ifelse(teams_away_isWinner, 0, 1),
         home_h2h = home_win_calc/(home_win_calc + away_win_calc),
         home_bet_price = 1/home_h2h,
         away_h2h = away_win_calc/(away_win_calc + home_win_calc),
         away_bet_price = 1/away_h2h,
         away_pitcher_id = teams_away_probablePitcher_id,
         away_pitcher = teams_away_probablePitcher_fullName,
         home_pitcher_id = teams_home_probablePitcher_id,
         home_pitcher = teams_home_probablePitcher_fullName
         
  ) %>% 
  group_by(teams_home_team_id) %>%
  fill(c(home_run_diff, home_runs_scored, home_runs_allowed), .direction = "down") %>%
  ungroup() %>% group_by(teams_away_team_id) %>%
  fill(c(away_run_diff, away_runs_scored, away_runs_allowed), .direction = "down") %>%
  ungroup()

#day1 <- as.Date(max(check_25$officialDate)[1])
day1 <- format(Sys.time() - 60*60*10, "%Y-%m-%d")

bets <- check_25 %>%
  filter(status_codedGameState %in% c('S','P')) %>%
  dplyr::select(gamePk, gameDate, teams_home_team_name,teams_away_team_name, home_win_calc, away_win_calc, home_h2h, away_h2h,
                home_bet_price, away_bet_price, home_pitcher, home_pitcher_id, away_pitcher, away_pitcher_id,
                home_runs_scored, home_runs_allowed, away_runs_scored, away_runs_allowed, away_run_diff, home_run_diff) %>%
  mutate(gameDate = as.POSIXct(gameDate, format = "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")) %>%
  mutate(gameDate = format(gameDate, "%Y-%m-%d %H"),
         away_pitcher_id=ifelse(is.na(away_pitcher_id), 547179, away_pitcher_id),
         home_pitcher_id = ifelse(is.na(home_pitcher_id), 547179, home_pitcher_id))

#safe_get_stats <- purrr::safely(get_pitcher_stats_until_game)
#
#home_pitchers <- furrr::future_map2(
#       check_25$home_pitcher_id,
#       as.Date(check_25$gameDate),
#       ~ safe_get_stats(.x, .y, season = 2025),
#       .progress = TRUE
#   ) %>% 
#       map("result") %>%
#       bind_rows() %>%
#       rename_with(~ paste0("home_", .))

#home_pitchers <- furrr::future_map2(
#  check_25$home_pitcher_id,
#  as.Date(check_25$gameDate),
#  ~ get_pitcher_stats_until_game(.x, .y, season = 2025), .progress = TRUE
#)  %>% bind_rows() %>%
#  rename_with(~ paste0("home_", .))

pid_n <- bets$away_pitcher_id %>% unique() %>% as.list()

away_pitchers_today <- map(
  pid_n,
  ~ {
    Sys.sleep(0.5)
    get_pitcher_stats_for_game(.x)},
  .progress = TRUE
) %>% 
  bind_rows() %>%
  rename_with(~ paste0("away_", .)) %>%
  unique()

pidd_n <- bets$home_pitcher_id %>% unique() %>% as.list()

home_pitchers_today <- map(
  pidd_n,
  ~ {
    Sys.sleep(0.5)
    get_pitcher_stats_for_game(.x)},
  .progress = TRUE
) %>% 
  bind_rows() %>%
  rename_with(~ paste0("home_", .)) %>% unique()


#fin_df <- check_25 %>%
#  dplyr::select(gamePk, gameDate, teams_home_team_name,teams_away_team_name, home_win_calc, away_win_calc, home_h2h, away_h2h,
#                home_bet_price, away_bet_price, home_pitcher, home_pitcher_id, away_pitcher, away_pitcher_id, home_wins,
#                away_runs_scored, away_runs_allowed, home_runs_scored, home_runs_allowed) %>%
#  mutate(gameDate = as.POSIXct(gameDate, format = "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")) %>%
#  mutate(gameDate = format(gameDate, "%Y-%m-%d %H")) 



b1 <- left_join(bets, away_pitchers_today, c("away_pitcher_id" = "away_player_id")) %>%
  left_join(home_pitchers_today, c("home_pitcher_id" = "home_player_id")) #%>% na.omit()

## loading in previously trained models for ensemble model approach
elasticnet_model <- readRDS("C:/Users/Owen/OneDrive/RGit/Baseball/elasticnet_model.R")
rf_model <- readRDS("C:/Users/Owen/OneDrive/RGit/Baseball/rf_model.R")
xgb_model <- readRDS("C:/Users/Owen/OneDrive/RGit/Baseball/xgb_model.R")


predict_pitcher_matchup <- function(new_data, model_type = "ensemble") {
  # Apply same feature engineering
  new_data_enhanced <- create_pitcher_interaction_features(new_data)
  new_data_final <- new_data_enhanced[, final_features[!final_features %in% 'target']]
  
  if (model_type == "elasticnet") {
    new_matrix <- model.matrix(~ ., data = new_data_final)[, -1]
    return(predict(elasticnet_model, new_matrix, type = "response")[,1])
  } else if (model_type == "rf") {
    return(predict(rf_model, new_data_final, type = "prob")[, "1"])
  } else if (model_type == "xgb") {
    new_dmatrix <- xgb.DMatrix(data = as.matrix(new_data_final))
    return(predict(xgb_model, new_dmatrix))
  } else if (model_type == "ensemble") {
    new_matrix <- model.matrix(~ ., data = new_data_final)[, -1]
    new_dmatrix <- xgb.DMatrix(data = as.matrix(new_data_final))
    
    pred_en <- predict(elasticnet_model, new_matrix, type = "response")[,1]
    pred_rf <- predict(rf_model, new_data_final, type = "prob")[, "1"]
    pred_xgb <- predict(xgb_model, new_dmatrix)
    
    # Weighted ensemble
    weights <- c(0.3456388, 0.3280021, 0.3263591)
    return(#weights[model_comparison$Model == "Elastic Net"] * pred_en +
      #  weights[model_comparison$Model == "Random Forest"] * pred_rf +
      #  weights[model_comparison$Model == "XGBoost"] * pred_xgb)
      0.3263591 *  pred_en +
        0.3456388 * pred_rf +
        0.3280021 * pred_xgb)
  }
}

create_pitcher_interaction_features <- function(df) {
  df_int <- df
  
  # PITCHING QUALITY DIFFERENTIALS
  df_int$era_advantage <- df_int$away_cum_era - df_int$home_cum_era  # Lower ERA is better
  df_int$fip_advantage <- df_int$away_fip - df_int$home_fip  # Lower FIP is better
  df_int$whip_advantage <- df_int$away_whip - df_int$home_whip  # Lower WHIP is better
  
  # PITCHER CONTROL METRICS
  df_int$walk_control_diff <- df_int$away_wlk_per_9 - df_int$home_wlk_per_9  # Lower walks better
  df_int$strike_pct_diff <- df_int$home_stk_pct_mean - df_int$away_stk_pct_mean  # Higher strikes better
  
  # PITCHER EFFECTIVENESS (per inning rates)
  df_int$home_k_per_9 <- (df_int$home_cum_so / df_int$home_cum_inn) * 9
  df_int$away_k_per_9 <- (df_int$away_cum_so / df_int$away_cum_inn) * 9
  df_int$strikeout_advantage <- df_int$home_k_per_9 - df_int$away_k_per_9
  
  df_int$home_hr_per_9 <- (df_int$home_cum_hr / df_int$home_cum_inn) * 9
  df_int$away_hr_per_9 <- (df_int$away_cum_hr / df_int$away_cum_inn) * 9
  df_int$hr_prevention_advantage <- df_int$away_hr_per_9 - df_int$home_hr_per_9
  
  # PITCHER WORKLOAD & FATIGUE INDICATORS
  df_int$home_bf_per_game <- df_int$home_cum_bf / df_int$home_games
  df_int$away_bf_per_game <- df_int$away_cum_bf / df_int$away_games
  df_int$workload_diff <- df_int$away_bf_per_game - df_int$home_bf_per_game
  
  df_int$home_inn_per_game <- df_int$home_cum_inn / df_int$home_games
  df_int$away_inn_per_game <- df_int$away_cum_inn / df_int$away_games
  df_int$stamina_advantage <- df_int$home_inn_per_game - df_int$away_inn_per_game
  
  # HITTING QUALITY ALLOWED BY PITCHERS
  df_int$avg_against_diff <- df_int$away_avg - df_int$home_avg  # Lower avg against is better
  df_int$obp_against_diff <- df_int$away_obp - df_int$home_obp
  df_int$slg_against_diff <- df_int$away_slg - df_int$home_slg
  df_int$woba_against_diff <- df_int$away_avg_woba - df_int$home_avg_woba
  
  # COMPOSITE PITCHER QUALITY SCORES
  # Normalize key metrics and create composite scores
  df_int$home_pitcher_quality <- -scale(df_int$home_cum_era)[,1] + 
    scale(df_int$home_k_per_9)[,1] - 
    scale(df_int$home_wlk_per_9)[,1] -
    scale(df_int$home_avg)[,1]
  
  df_int$away_pitcher_quality <- -scale(df_int$away_cum_era)[,1] + 
    scale(df_int$away_k_per_9)[,1] - 
    scale(df_int$away_wlk_per_9)[,1] -
    scale(df_int$away_avg)[,1]
  
  df_int$pitcher_quality_advantage <- df_int$home_pitcher_quality - df_int$away_pitcher_quality
  
  # MARKET EFFICIENCY WITH PITCHING
  df_int$bet_odds_ratio <- log(df_int$home_bet_price / df_int$away_bet_price)
  df_int$market_pitcher_efficiency <- df_int$bet_odds_ratio * df_int$era_advantage
  
  # INTERACTION TERMS
  # Pitcher quality vs market expectations
  df_int$pitcher_market_int <- df_int$pitcher_quality_advantage * df_int$bet_odds_ratio
  
  # Control vs power (walks vs strikeouts)
  df_int$control_power_int <- df_int$strike_pct_diff * df_int$strikeout_advantage
  
  # Workload vs effectiveness
  df_int$workload_era_int <- df_int$workload_diff * df_int$era_advantage
  
  # Experience vs current form
  df_int$experience_form_int <- (df_int$home_games - df_int$away_games) * df_int$era_advantage
  
  # Hard contact prevention
  df_int$contact_quality_prevention <- df_int$home_avg_launch_speed - df_int$away_avg_launch_speed
  df_int$contact_prevention_int <- df_int$contact_quality_prevention * df_int$avg_against_diff
  
  # PERFORMANCE CONSISTENCY
  # Difference between current ERA and cumulative ERA (recent form)
  df_int$home_era_trend <- df_int$home_era - df_int$home_cum_era
  df_int$away_era_trend <- df_int$away_era - df_int$away_cum_era
  df_int$era_trend_advantage <- df_int$away_era_trend - df_int$home_era_trend
  
  # Performance prediction interaction
  df_int$performance_prediction_int <- df_int$home_win_calc * df_int$pitcher_quality_advantage
  
  return(df_int)
}


# Select final features - focus on most predictive pitcher metrics
final_features <- c(
  # Core performance metrics
  'home_win_calc', 'away_win_calc', 'home_h2h', 'away_h2h',
  
  # Pitcher quality differentials
  'era_advantage', 'fip_advantage', 'whip_advantage',
  'walk_control_diff', 'strike_pct_diff', 'strikeout_advantage',
  'hr_prevention_advantage', 'avg_against_diff', 'woba_against_diff',
  
  # Workload and experience
  'workload_diff', 'stamina_advantage', 'experience_form_int',
  
  # Composite metrics
  'pitcher_quality_advantage', 'era_trend_advantage',
  
  # Market integration
  'bet_odds_ratio', 'market_pitcher_efficiency', 'pitcher_market_int',
  
  # Key interactions
  'control_power_int', 'workload_era_int', 'contact_prevention_int',
  'performance_prediction_int',
  
  # Key raw metrics for context
  'home_cum_era', 'away_cum_era', 'home_fip', 'away_fip',
  'home_k_per_9', 'away_k_per_9',
  
  'target'
)

library(tidyverse)
library(caret)
library(randomForest)
library(xgboost)
library(glmnet)
library(corrplot)
library(pROC)

#predictions <- predict_win_probability(b1, "ensemble")
predictions <- predict_pitcher_matchup(b1, "ensemble")


b2 <- cbind(predictions,b1)

#removed apikey for obvious reasons
api_key = ##########

# need to add in betting prices from odds-api and join onto calc'd bets
## alternative apikey=315ca01b353fcd1cee7799a3957e8c85
odds_url <- paste0("https://api.the-odds-api.com/v4/sports/baseball_mlb/odds/?apiKey=",api_key, "&regions=au&markets=h2h,spreads,totals&date=2025-05-18T12:00:00Z")
odds_sports  <- GET(odds_url)
print(odds_sports$headers$`x-requests-remaining`)
odds_content <- content(odds_sports, "parsed", simplifyVector = TRUE)
odds_contents <- content(odds_sports, "parsed", simplifyVector = TRUE) %>% 
  unnest(bookmakers) %>%
  dplyr::select(-key, -last_update) %>%
  unnest(markets) %>%
  unnest(outcomes)

od1 <- odds_contents %>% spread(key = 'title', value = 'price') %>%
  group_by(id, sport_key, sport_title, commence_time, home_team, away_team, key, name, point) %>% 
  summarise(across(everything(), ~ first(na.omit(.)), .names = "condensed_{col}"), .groups = "keep") %>%
  mutate(commence_time = as.POSIXct(commence_time, format = "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")) %>%
  mutate(commence_time = format(commence_time, "%Y-%m-%d %H"))

h2h <- od1 %>% ungroup() %>% filter(key=='h2h')
library(dplyr)

home <- h2h %>%
  filter(name == home_team) %>%
  mutate(
    home_Ladbrokes = if ("condensed_Ladbrokes" %in% colnames(.)) condensed_Ladbrokes else NA,
    home_betfair = if ("condensed_Betfair" %in% colnames(.)) condensed_Betfair else NA,
    home_playUp = if ("condensed_PlayUp" %in% colnames(.)) condensed_PlayUp else NA,
    home_TAB = if ("condensed_TAB" %in% colnames(.)) condensed_TAB else NA,
  ) %>%
  transmute(
    date = commence_time,
    home_team = name,
    home_BetRight = `condensed_Bet Right`,
    home_betr = condensed_Betr,
    home_betfair = home_betfair,
    home_Ladbrokes = home_Ladbrokes,
    home_neds = condensed_Neds,
    home_playUp = home_playUp,
    home_pointsbet = `condensed_PointsBet (AU)`,
    home_sportsbet = condensed_SportsBet,
    home_TAB = home_TAB,
    home_tabtouch = condensed_TABtouch,
    home_unibet = condensed_Unibet
  ) %>%
  mutate(
    home_team = ifelse(home_team == "Oakland Athletics", "Athletics", home_team)
  )
away <- h2h %>%
  filter(name==away_team) %>%
  mutate(
    away_Ladbrokes = if ("condensed_Ladbrokes" %in% colnames(.)) condensed_Ladbrokes else NA,
    away_betfair = if ("condensed_Betfair" %in% colnames(.)) condensed_Betfair else NA,
    away_playUp = if ("condensed_PlayUp" %in% colnames(.)) condensed_PlayUp else NA,
    away_TAB = if ("condensed_TAB" %in% colnames(.)) condensed_TAB else NA,
  ) %>%
  transmute(date = (commence_time), #as.Date(commence_time),
            away_team = name,
            away_BetRight = `condensed_Bet Right`,
            away_betr = condensed_Betr,
            away_betfair = away_betfair,
            away_Ladbrokes = away_Ladbrokes,
            away_neds = condensed_Neds,
            away_playUp = away_playUp,
            away_pointsbet = `condensed_PointsBet (AU)`,
            away_sportsbet = condensed_SportsBet,
            away_TAB = away_TAB,
            away_tabtouch = condensed_TABtouch,
            away_unibet = condensed_Unibet
  )  %>%
  mutate(away_team = ifelse(away_team=="Oakland Athletics", "Athletics", away_team))


bets_total_final <- b2 %>% 
  mutate(date = gameDate) %>%
  left_join(home, by= c('teams_home_team_name'="home_team", 'date')) %>%
  left_join(away, by= c('teams_away_team_name'="away_team", 'date')) %>%
  group_by(gameDate, teams_home_team_name, teams_away_team_name) %>%
  mutate(max_home = max(home_betr, home_Ladbrokes, home_neds, home_playUp, home_pointsbet,
                        home_sportsbet, home_TAB, home_tabtouch, home_unibet, na.rm = TRUE),
         max_away = max(away_betr, away_Ladbrokes, away_neds, away_playUp, away_pointsbet,
                        away_sportsbet, away_TAB, away_tabtouch, away_unibet, na.rm = TRUE),
         home_bet_calc = 1/max_home,
         away_bet_calc = 1/max_away,
         home_pred = predictions,
         away_pred = (1-predictions),
         home_win_pred =ifelse(home_pred>(1/max_home)+0.05,1,0),
         away_win_pred = ifelse(away_pred>(1/max_away)+0.05,1,0),
         home_pred=1/home_pred,
         away_pred=1/away_pred) %>%
  relocate(home_pred,away_pred,home_win_pred,away_win_pred,teams_home_team_name, teams_away_team_name, home_pitcher, away_pitcher,
           max_home, max_away, home_h2h, away_h2h, home_TAB, away_TAB, home_pointsbet, away_pointsbet,
           home_sportsbet, away_sportsbet, home_unibet, away_unibet)

write.csv(bets_total_final,paste0("C:/Users/Owen/OneDrive/RGit/Baseball/h2h_preds/baseball_h2h_",day1,"_bets_data.csv"))
write.csv(od1, paste0("C:/Users/Owen/OneDrive/Owen/Odds/MLB/upcoming_games_",day1,"_odds.csv"))


# Install necessary packages if you haven't already
# install.packages("httr")
# install.packages("jsonlite")
# install.packages("dplyr")
# install.packages("purrr")
# install.packages("lubridate") # For date manipulation

library(httr)
library(jsonlite)
library(dplyr)
library(purrr)
library(lubridate)

get_schedule_mlb_r <- function(start_date, end_date = start_date) {
  # Ensure dates are in YYYY-MM-DD format
  start_date_str <- as.character(start_date)
  end_date_str <- as.character(end_date)
  
  # Construct URL to get schedule for the date range
  schedule_url <- paste0(
    "https://statsapi.mlb.com/api/v1/schedule?sportId=1&hydrate=probablePitcher&startDate=",
    start_date_str, "&endDate=", end_date_str
  )
  
  # Fetch schedule data
  schedule_resp <- GET(schedule_url)
  
  # Check for HTTP errors
  if (http_error(schedule_resp)) {
    warning(paste("HTTP Error:", http_status(schedule_resp)$reason))
    return(data.frame())
  }
  
  # Parse the JSON content
  schedule_data <- content(schedule_resp, "parsed")
  
  # Extract games data
  if (!is.null(schedule_data$dates) && length(schedule_data$dates) > 0) {
    # Extract games from each date and combine
    games <- map_df(schedule_data$dates, function(date_entry) {
      if (!is.null(date_entry$games) && length(date_entry$games) > 0) {
        # Flatten relevant game details
        map_df(date_entry$games, function(game) {
          data.frame(
            game_pk = game$gamePk,
            officialDate = game$officialDate,
            gameType = game$gameType,
            detailedState = game$status$detailedState,
            home_team_name = game$teams$home$team$name,
            away_team_name = game$teams$away$team$name,
            home_probable_pitcher = if (!is.null(game$teams$home$probablePitcher$fullName)) game$teams$home$probablePitcher$fullName else NA_character_,
            away_probable_pitcher = if (!is.null(game$teams$away$probablePitcher$fullName)) game$teams$away$probablePitcher$fullName else NA_character_,
            venue_name = game$venue$name,
            doubleHeader = game$doubleHeader,
            gameNumber = game$gameNumber,
            stringsAsFactors = FALSE
          )
        })
      } else {
        return(data.frame()) # Return empty data frame if no games for the date
      }
    })
    
    # Convert officialDate to Date type for comparison
    games$officialDate <- ymd(games$officialDate)
    
    # Filter the DataFrame similar to the original R function
    b1 <- games %>%
      filter(
        officialDate < today() + days(1), # Filter for games on or before today
        gameType == 'R',
        detailedState %in% c('Final')
      )
    
    return(b1)
  } else {
    message("No game data found for the specified dates.")
    return(data.frame())
  }
}

# Example usage:
# Fetch data for a single day (e.g., today)
#games_today <- get_schedule_mlb_r(Sys.Date())
# print(head(games_today))

# Fetch data for a date range (e.g., three days in September 2023)
games_range <- get_schedule_mlb_r("2025-03-01", "2025-09-30")
# print(head(games_range))

get_play_by_play <- function(game_id) {
  # Construct URL to get play-by-play data for the game
  pbp_url <- paste0("https://statsapi.mlb.com/api/v1.1/game/", game_id, "/feed/live")
  
  # Fetch play-by-play data
  pbp_resp <- GET(pbp_url)
  
  # Parse the JSON content
  pbp_data <- content(pbp_resp, "parsed", simplifyVector = TRUE)
  
  # Extract all plays from the JSON data
  plays <- pbp_data$liveData$plays$allPlays %>%
    mutate(game_pk = game_id) %>%
    group_by(game_pk,atBatIndex) %>% 
    mutate(total_runs = result$awayScore + result$homeScore) %>%
    ungroup() %>%
    mutate(outs = ifelse(count$outs== 0,0,
                         ifelse(row_number()==1,count$outs,
                                ifelse(lag(count$outs,1)==3,
                                       count$outs,
                                       count$outs - lag(count$outs, 1))
                         )
    )
    ) %>%
    ungroup() %>%
    mutate(run_outcome = ifelse(row_number()==1,0,total_runs - lag(total_runs, 1)),
           date = as.Date(about$startTime, format = "%Y-%m-%d"),
           inning = ifelse(about$isTopInning, 
                           paste0(about$inning, "T"), 
                           paste0(about$inning, "B")),
           home_score = result$homeScore,
           away_score = result$awayScore,
           batting_team = ifelse(about$isTopInning,
                                 pbp_data$gameData$teams$away$name,
                                 pbp_data$gameData$teams$home$name),
           pitching_team = ifelse(about$isTopInning,
                                  pbp_data$gameData$teams$home$name,
                                  pbp_data$gameData$teams$away$name),
           starting_pitcher = ifelse(about$isTopInning,
                                     if ("home" %in% names(pbp_data$gameData$probablePitcher)) {
                                       pbp_data$gameData$probablePitcher$home$fullName
                                     } else {
                                       rep(NA_character_, n())
                                     },
                                     if ("away" %in% names(pbp_data$gameData$probablePitcher)) {
                                       pbp_data$gameData$probablePitcher$away$fullName
                                     } else {
                                       rep(NA_character_, n())
                                     }),
           base_occ_1b = matchup$postOnFirst$fullName,
           base_occ_2b = if ("postOnSecond" %in% names(matchup)) {
             matchup$postOnSecond$fullName
           } else {
             rep(NA_character_, n())
           },
           base_occ_3b = if ("postOnThird" %in% names(matchup)) {
             matchup$postOnThird$fullName
           } else {
             rep(NA_character_, n())
           },
           play_event = result$event,
    )
  
  plays1 <- plays %>%
    select(game_pk, date, inning, home_score, away_score,
           batting_team, base_occ_1b, base_occ_2b, base_occ_3b,
           ,pitching_team, starting_pitcher, play_event,
           outs, run_outcome) %>%
    ungroup()
  
  return(plays1)
}

games <- future_map(games_range$game_pk, get_play_by_play, .progress = TRUE)

library(ggplot2)        # ggplot: plotting functions
library(ggridges)       # density ridges plot add-on
library(viridis)        # viridis color palette for plots
library(bayesplot)      # Plot mcmc results
library(rstan)          # R interface for Stan programming language
library(tidyverse)      # data wrangling functions
library(lubridate)      # time & date functions
library(parallel)       # support for parallel programming
library(reshape2)       # reshape grouped data from wide to long format
library(loo)            # LOO-PSIS Bayesian model analysis
library(brms)           # Bayesian regression models for distribution fitting
library(pbapply)    


data <- bind_rows(games)


#### 2. Data wrangling and initial team observations ####
# Strip the last letter and convert inning to numeric ("1T" or "1B" becomes 1)
data <- data %>%
  mutate(inning_numeric = as.numeric(str_extract(inning, "\\d+")),
         game_id = game_pk)

# Identify unique teams and pitchers
team_info <- data %>%
  group_by(game_id) %>%
  summarise(
    date = first(date),
    away_team = first(batting_team),
    home_team = first(pitching_team),
    home_starting_pitcher = first(starting_pitcher),
    away_starting_pitcher = first(starting_pitcher[batting_team != first(batting_team)]))

# Extract the last home_score and away_score for each game_id
score_info <- data %>%
  group_by(game_id) %>%
  summarise(
    home_true_score = last(home_score),
    away_true_score = last(away_score))

# Helper function to count run outcomes for specific teams
count_runs <- function(df, team_column, team_name) {
  df %>%
    filter(!!sym(team_column) == team_name) %>%
    group_by(game_id) %>%
    summarise(
      run_1 = sum(run_outcome == 1, na.rm = TRUE),
      run_2 = sum(run_outcome == 2, na.rm = TRUE),
      run_3 = sum(run_outcome == 3, na.rm = TRUE),
      run_4 = sum(run_outcome == 4, na.rm = TRUE))
}

# Initialize lists to store the results
away_runs_list <- list()
home_runs_list <- list()

# Loop through each game to count the runs
for (game in unique(data$game_id)) {
  away_team <- team_info$away_team[team_info$game_id == game]
  home_team <- team_info$home_team[team_info$game_id == game]
  
  away_runs <- count_runs(data %>% filter(game_id == game), "batting_team", away_team)
  home_runs <- count_runs(data %>% filter(game_id == game), "batting_team", home_team)
  
  away_runs_list[[game]] <- away_runs
  home_runs_list[[game]] <- home_runs
}

# Combine all results into single data frames
away_runs <- bind_rows(away_runs_list)
home_runs <- bind_rows(home_runs_list)

# Merge all information into a single data frame
final_data <- team_info %>%
  left_join(away_runs, by = "game_id") %>%
  rename(away_run_1 = run_1, away_run_2 = run_2, away_run_3 = run_3, away_run_4 = run_4) %>%
  left_join(home_runs, by = "game_id") %>%
  rename(home_run_1 = run_1, home_run_2 = run_2, home_run_3 = run_3, home_run_4 = run_4) %>%
  left_join(score_info, by = "game_id")

# View the final transformed data
head(final_data)

# Calculate weighted runs
rankings <- final_data %>%
  mutate(
    total_home_runs = home_run_1 * 1 + home_run_2 * 2 + home_run_3 * 3 + home_run_4 * 4,
    total_away_runs = away_run_1 * 1 + away_run_2 * 2 + away_run_3 * 3 + away_run_4 * 4,
    run_differential = total_home_runs - total_away_runs)

# Aggregate run differential by team
team_strengths <- rankings %>%
  select(home_team, run_differential) %>%
  rename(team = home_team) %>%
  bind_rows(
    rankings %>%
      select(away_team, run_differential) %>%
      mutate(run_differential = -run_differential) %>%
      rename(team = away_team)) %>%
  group_by(team) %>%
  summarise(average_run_differential = mean(run_differential, na.rm = TRUE))

# Print the resulting dataframe
print(team_strengths)


#### 3. Plot initial team MOV rankings ####
ggplot(team_strengths, aes(x = reorder(team, average_run_differential), y = average_run_differential, fill = average_run_differential)) +
  geom_bar(stat = "identity") +
  scale_fill_viridis_c(option = "C", direction = -1) +
  coord_flip() +
  labs(x = "Team", y = "Average Run Differential", fill = "Average Run Differential") +
  theme_minimal() +
  theme(legend.position = "none")


#### 4. Bayesian model selection with brms & LOO-PSIS ####
# Prepare the data
model_selection <- final_data %>%
  select(game_id, home_run_1, home_run_2, home_run_3, home_run_4,
         away_run_1, away_run_2, away_run_3, away_run_4) %>%
  gather(key = "type", value = "count", -game_id)

# Fit Poisson and Negative Binomial models using brms
fit_poisson <- function(data, formula) {
  brm(formula, data = data, family = poisson(), cores = 4, iter = 2000, chains = 4)
}

fit_nbinom <- function(data, formula) {
  brm(formula, data = data, family = negbinomial(), cores = 4, iter = 2000, chains = 4)
}

fit_bbinom <- function(data, formula) {
  brm(formula, data = data, family = zero_inflated_negbinomial(), cores = 4, iter = 2000, chains = 4)
}


# Split the data for each run type
scoring_vars_list <- list(
  "run_1" = model_selection %>% filter(type %in% c("home_run_1", "away_run_1")),
  "run_2" = model_selection %>% filter(type %in% c("home_run_2", "away_run_2")),
  "run_3" = model_selection %>% filter(type %in% c("home_run_3", "away_run_3")),
  "run_4" = model_selection %>% filter(type %in% c("home_run_4", "away_run_4"))
)

fit_models <- function(data) {
  list(
    poisson = fit_poisson(data, count ~ 1),
    nbinom = fit_nbinom(data, count ~ 1),
    bbinom = fit_bbinom(data, count ~ 1)
  )
}

# Fit models for each run type
#models <- lapply(scoring_vars_list, fit_models)
#
## Perform LOO-PSIS for each model
#loo_results <- lapply(models, function(model) {
#  list(
#    poisson = loo(model$poisson),
#    nbinom = loo(model$nbinom),
#    bbinom = loo(model$bbinom)
#  )
#})
#
## Compare models using LOO-PSIS
#compare_results <- lapply(loo_results, function(loo_res) {
#  loo_compare(loo_res$poisson, loo_res$nbinom, loo_res$bbinom)
#})
#
## Print comparisons
#print(compare_results)


#### 5. Modeling in Stan ####
# Create unique team IDs
teams <- unique(c(final_data$home_team, final_data$away_team))
team_ids <- setNames(seq_along(teams), teams)

# Map team names to their corresponding IDs
final_data <- final_data %>% mutate(
  home_team_id = team_ids[home_team],
  away_team_id = team_ids[away_team])

# Prepare the data
final_data <- final_data %>%
  select(game_id, home_team, away_team, home_starting_pitcher, away_starting_pitcher,
         home_run_1, home_run_2, home_run_3, home_run_4,
         away_run_1, away_run_2, away_run_3, away_run_4)

final_data <- final_data %>%
  mutate(home_starting_pitcher = ifelse(is.na(home_starting_pitcher), "Unknown", home_starting_pitcher),
         away_starting_pitcher = ifelse(is.na(away_starting_pitcher), "Unknown", away_starting_pitcher))

# Convert team and pitcher names to integer indices
teams <- unique(c(final_data$home_team, final_data$away_team))
pitchers <- unique(c(final_data$home_starting_pitcher, final_data$away_starting_pitcher))

team_indices <- setNames(seq_along(teams), teams)
pitcher_indices <- setNames(seq_along(pitchers), pitchers)

final_data <- final_data %>%
  mutate(
    home_team_id = team_indices[home_team],
    away_team_id = team_indices[away_team],
    home_pitcher_id = pitcher_indices[home_starting_pitcher],
    away_pitcher_id = pitcher_indices[away_starting_pitcher])

# Replace NA values with zeros in the final_data dataframe
final_data <- final_data %>%
  mutate(home_starting_pitcher = ifelse(is.na(home_starting_pitcher), "Unknown", home_starting_pitcher),
         away_starting_pitcher = ifelse(is.na(away_starting_pitcher), "Unknown", away_starting_pitcher)) %>%
  mutate_all(~replace_na(., 0))

# Prepare the data for Stan
stan_data <- list(
  N = nrow(final_data),                      # number of games
  T = length(teams),                         # number of teams
  P = length(pitchers),                      # number of pitchers
  home_team = final_data$home_team_id,       # home team indices for each game
  away_team = final_data$away_team_id,       # away team indices for each game
  home_pitcher = final_data$home_pitcher_id, # home starting pitcher indices for each game
  away_pitcher = final_data$away_pitcher_id, # away starting pitcher indices for each game
  home_run_1 = final_data$home_run_1,        # number of 1 run scores for home team
  away_run_1 = final_data$away_run_1,        # number of 1 run scores for away team
  home_run_2 = final_data$home_run_2,        # number of 2 run scores for home team
  away_run_2 = final_data$away_run_2,        # number of 2 run scores for away team
  home_run_3 = final_data$home_run_3,        # number of 3 run scores for home team
  away_run_3 = final_data$away_run_3,        # number of 3 run scores for away team
  home_run_4 = final_data$home_run_4,        # number of 4 run scores for home team
  away_run_4 = final_data$away_run_4)        # number of 4 run scores for away team

# Specify Stan model
stan_model_code <- "
data {
    int<lower=1> N;                             // Number of games
    int<lower=1> T;                             // Number of teams
    int<lower=1> P;                             // Number of pitchers
    int home_team[N];                           // home team index
    int away_team[N];                           // Away team index
    int home_pitcher[N];                        // Starting pitcher index home
    int away_pitcher[N];                        // Starting pitcher index away
    int home_run_1[N];                          // 1 run scores home
    int away_run_1[N];                          // 1 run scores away
    int home_run_2[N];                          // 2 run scores home
    int away_run_2[N];                          // 2 run scores away
    int home_run_3[N];                          // 3 run scores home
    int away_run_3[N];                          // 3 run scores away
    int home_run_4[N];                          // 4 runs scores home
    int away_run_4[N];                          // 4 runs scores away
}
parameters {
    real<lower=0> theta_run_1;                  // 1 run theta dispersion parameter
    real<lower=0> theta_run_2;                  // 2 run theta dispersion parameter
    real<lower=0> theta_run_3;                  // 3 run theta dispersion parameter
    real<lower=0> home_advantage;               // Home advantage

    real<lower=0> int_run_1;                    // 1 run intercept
    real<lower=0> int_run_2;                    // 2 run intercept
    real<lower=0> int_run_3;                    // 3 run intercept
    real<lower=0> int_run_4;                    // 4 run intercept

    vector[T] att_run_1_raw;                    // Raw 1 run OFF
    vector[T] def_run_1_raw;                    // Raw 1 run DEF
    vector[T] att_run_2_raw;                    // Raw 2 run OFF
    vector[T] def_run_2_raw;                    // Raw 2 run DEF
    vector[T] att_run_3_raw;                    // Raw 3 run OFF
    vector[T] def_run_3_raw;                    // Raw 3 run DEF
    vector[T] att_run_4_raw;                    // Raw 4 run OFF
    vector[T] def_run_4_raw;                    // Raw 4 run DEF
    vector[P] pitcher_ability_raw;              // Raw starting pitcher rating
}
transformed parameters {
    vector[T] att_run_1;                        // centered 1 run OFF
    vector[T] def_run_1;                        // centered 1 run DEF
    vector[T] att_run_2;                        // centered 2 run OFF
    vector[T] def_run_2;                        // centered 2 run DEF
    vector[T] att_run_3;                        // centered 3 run OFF
    vector[T] def_run_3;                        // centered 3 run DEF
    vector[T] att_run_4;                        // centered 4 run OFF
    vector[T] def_run_4;                        // centered 4 run DEF
    vector[P] pitcher_ability;                  // centered starting pitcher rating

    // Center OFF & DEF to have mean zero
    att_run_1 = att_run_1_raw - mean(att_run_1_raw);
    def_run_1 = def_run_1_raw - mean(def_run_1_raw);
    att_run_2 = att_run_2_raw - mean(att_run_2_raw);
    def_run_2 = def_run_2_raw - mean(def_run_2_raw);
    att_run_3 = att_run_3_raw - mean(att_run_3_raw);
    def_run_3 = def_run_3_raw - mean(def_run_3_raw);
    att_run_4 = att_run_4_raw - mean(att_run_4_raw);
    def_run_4 = def_run_4_raw - mean(def_run_4_raw);
    pitcher_ability = pitcher_ability_raw - mean(pitcher_ability_raw);
}
model {
    // Priors for global parameters
    home_advantage ~ normal(0, 0.08);            // Home advantage prior
    int_run_1 ~ normal(1, 0.2);                 // 1 run intercept prior
    int_run_2 ~ normal(1, 0.2);                 // 2 run intercept prior
    int_run_3 ~ normal(0.5, 0.2);               // 3 run intercept prior
    int_run_4 ~ normal(0.25, 0.2);              // 4 run intercept prior
    theta_run_1 ~ gamma(30, 1);                 // 1 run theta dispersion prior
    theta_run_2 ~ gamma(30, 1);                 // 2 run theta dispersion prior
    theta_run_3 ~ gamma(30, 1);                 // 3 run theta dispersion prior

    // Priors for team abilities
    att_run_1_raw ~ normal(0, 0.2);             // 1 run OFF prior
    def_run_1_raw ~ normal(0, 0.2);             // 1 run DEF prior
    att_run_2_raw ~ normal(0, 0.2);             // 2 run OFF prior
    def_run_2_raw ~ normal(0, 0.2);             // 2 run DEF prior
    att_run_3_raw ~ normal(0, 0.2);             // 3 run OFF prior
    def_run_3_raw ~ normal(0, 0.2);             // 3 run DEF prior
    att_run_4_raw ~ normal(0, 0.2);             // 4 run OFF prior
    def_run_4_raw ~ normal(0, 0.2);             // 4 run DEF prior
    pitcher_ability_raw ~ normal(0, 0.2);       // Starting pitcher rating prior

    // Likelihood for run events (1, 2 and 3 run events are negative binomial, 4 run events are Poisson)

    // 1 run
    home_run_1 ~ neg_binomial_2_log(att_run_1[home_team] + def_run_1[away_team] + home_advantage + int_run_1 + pitcher_ability[away_pitcher], theta_run_1);
    away_run_1 ~ neg_binomial_2_log(att_run_1[away_team] + def_run_1[home_team] + int_run_1 + pitcher_ability[home_pitcher], theta_run_1);

    // 2 runs
    home_run_2 ~ neg_binomial_2_log(att_run_2[home_team] + def_run_2[away_team] + home_advantage + int_run_2 + pitcher_ability[away_pitcher], theta_run_2);
    away_run_2 ~ neg_binomial_2_log(att_run_2[away_team] + def_run_2[home_team] + int_run_2 + pitcher_ability[home_pitcher], theta_run_2);

    // 3 runs
    home_run_3 ~ neg_binomial_2_log(att_run_3[home_team] + def_run_3[away_team] + home_advantage + int_run_3 + pitcher_ability[away_pitcher],theta_run_3);
    away_run_3 ~ neg_binomial_2_log(att_run_3[away_team] + def_run_3[home_team] + int_run_3 + pitcher_ability[home_pitcher], theta_run_3);

    // 4 runs
    home_run_4 ~ poisson_log(att_run_4[home_team] + def_run_4[away_team] + home_advantage + int_run_4 + pitcher_ability[away_pitcher]);
    away_run_4 ~ poisson_log(att_run_4[away_team] + def_run_4[home_team] + int_run_4 + pitcher_ability[home_pitcher]);
}
"

# fit Stan model with mcmc
fit <- stan(
  model_code = stan_model_code,
  data = stan_data,
  iter = 8000,
  warmup = 1000,
  chains = 4,
  cores = 6,
  seed = 1,
  init = "random",
  control = list(max_treedepth = 10))

# Print Stan fit
print(fit)

# Print selected parameter trace plots
traceplot(fit, pars = c("int_run_1", "int_run_2", "int_run_3", "int_run_4"))


#### 6. Plot estimated posterior team strength ####
# Extract parameters from the fitted model
posterior <- rstan::extract(fit)

# Prepare data for plotting
team_strengths <- data.frame(
  team = rep(teams, each = nrow(posterior$att_run_1)),
  att_run_1 = c(posterior$att_run_1),
  def_run_1 = c(posterior$def_run_1),
  att_run_2 = c(posterior$att_run_2),
  def_run_2 = c(posterior$def_run_2),
  att_run_3 = c(posterior$att_run_3),
  def_run_3 = c(posterior$def_run_3),
  att_run_4 = c(posterior$att_run_4),
  def_run_4 = c(posterior$def_run_4))

# Calculate the aggregate ratings for each team
team_strengths_agg <- data.frame(
  team = rep(teams, each = nrow(posterior$att_run_1)),
  run_1_diff = c(posterior$att_run_1 - posterior$def_run_1),
  run_2_diff = c(posterior$att_run_2 - posterior$def_run_2),
  run_3_diff = c(posterior$att_run_3 - posterior$def_run_3),
  run_4_diff = c(posterior$att_run_4 - posterior$def_run_4))

# Convert data to long format for ggridges
team_strengths_agg_long <- team_strengths_agg %>%
  pivot_longer(cols = c(run_1_diff, run_2_diff, run_3_diff, run_4_diff), names_to = "metric", values_to = "value")

# Reverse the order of the teams for better visualization
team_strengths_agg_long <- team_strengths_agg_long %>%
  mutate(team = forcats::fct_rev(factor(team)))

# Plots for all teams
ggplot(team_strengths_agg_long, aes(x = value, y = team, fill = metric)) +
  geom_density_ridges(alpha = 0.8) +
  theme_minimal() +
  geom_vline(xintercept = 0, linetype = "dashed", color = viridis::viridis(1)) +
  labs(x = "Strength Difference", y = "Team") +
  scale_fill_viridis_d(name = "Metric", option = "E",
                       labels = c("1 Run Difference",
                                  "2 Runs Difference",
                                  "3 Runs Difference",
                                  "4 Runs Difference"))

# Plots for 1 selected team (add up to 4)
# Filter data for the specified teams
selected_teams <- c( "Atlanta Braves")
team_strengths_agg_long_selected <- team_strengths_agg_long %>%
  filter(team %in% selected_teams)

# Reverse the order of the teams for better visualization
team_strengths_agg_long_selected <- team_strengths_agg_long_selected %>%
  mutate(team = forcats::fct_rev(factor(team)))

# Plotting with ggridges and viridis color scheme
ggplot(team_strengths_agg_long_selected, aes(x = value, y = team, fill = metric)) +
  geom_density_ridges(alpha = 0.8) +
  theme_minimal() +
  geom_vline(xintercept = 0, linetype = "dashed", color = viridis::viridis(1)) +
  labs(x = "Strength Difference", y = "Team") +
  scale_fill_viridis_d(name = "Metric", option = "D",
                       labels = c("1 Run Difference",
                                  "2 Runs Difference",
                                  "3 Runs Difference",
                                  "4 Runs Difference")) +
  facet_wrap(~team, scales = "free_y")


#### 7. Simulating future games ####
# Extract parameters from the fitted model
posterior <- rstan::extract(fit)

# Prepare the parameters for simulation using the full posterior
params <- list(
  att_run_1 = posterior$att_run_1,
  def_run_1 = posterior$def_run_1,
  att_run_2 = posterior$att_run_2,
  def_run_2 = posterior$def_run_2,
  att_run_3 = posterior$att_run_3,
  def_run_3 = posterior$def_run_3,
  att_run_4 = posterior$att_run_4,
  def_run_4 = posterior$def_run_4,
  pitcher_ability = posterior$pitcher_ability,
  home_advantage = posterior$home_advantage,
  int_run_1 = posterior$int_run_1,
  int_run_2 = posterior$int_run_2,
  int_run_3 = posterior$int_run_3,
  int_run_4 = posterior$int_run_4,
  theta_run_1 = posterior$theta_run_1,
  theta_run_2 = posterior$theta_run_2,
  theta_run_3 = posterior$theta_run_3)

# Team names and IDs
teams <- unique(c(final_data$home_team, final_data$away_team))
team_ids <- setNames(1:length(teams), teams)
pitcher_ids <- pitcher_indices

# Function to map team names to team IDs
get_team_id <- function(team_name, team_ids) {
  return(team_ids[[team_name]])
}

# Function to simulate scores for different run events
simulate_scores <- function(home, att, def, pitcher, home_advantage, int, theta, dist_type) {
  if (home == 1) {
    log_mean <- att + def + pitcher + home_advantage + int
  } else {
    log_mean <- att + def + pitcher + int
  }
  log_mean[is.na(log_mean)] <- 0
  log_mean[!is.finite(log_mean)] <- 0
  mean <- exp(log_mean)
  mean <- ifelse(mean < 0, 0.1, mean)
  mean[is.na(mean)] <- 0.1
  mean[!is.finite(mean)] <- 0.1
  
  if (dist_type == "negbin") {
    # Debugging information
    if (any(!is.finite(theta) | theta <= 0 | is.na(theta))) {
      cat("Invalid theta value: ", theta, "\n")
    }
    theta <- ifelse(is.na(theta) | !is.finite(theta) | theta <= 0, 1, theta)
    # Debugging information
    if (any(!is.finite(mean) | mean <= 0 | is.na(mean))) {
      cat("Invalid mean value: ", mean, "\n")
    }
    scores <- rnbinom(1, mu = mean, size = theta)
  } else if (dist_type == "poisson") {
    # Debugging information
    if (any(!is.finite(mean) | mean <= 0 | is.na(mean))) {
      cat("Invalid mean value: ", mean, "\n")
    }
    scores <- rpois(1, lambda = mean)
  }
  
  return(scores)
}

# Function to simulate home team scores
simulate_home_scores <- function(home_team_id, away_team_id, home_pitcher_id, away_pitcher_id, params, n_simulations = 10000) {
  idx <- sample(1:length(params$home_advantage), n_simulations, replace = TRUE)
  home_advantage <- params$home_advantage[idx]
  
  scores <- data.frame(
    run_1 = numeric(n_simulations),
    run_2 = numeric(n_simulations),
    run_3 = numeric(n_simulations),
    run_4 = numeric(n_simulations)
  )
  
  scores$run_1 <- pbsapply(1:n_simulations, function(i) simulate_scores(1, params$att_run_1[idx[i], home_team_id], params$def_run_1[idx[i], away_team_id], params$pitcher_ability[idx[i], away_pitcher_id], home_advantage[i], params$int_run_1[idx[i]], params$theta_run_1[idx[i]], "negbin"))
  scores$run_2 <- pbsapply(1:n_simulations, function(i) simulate_scores(1, params$att_run_2[idx[i], home_team_id], params$def_run_2[idx[i], away_team_id], params$pitcher_ability[idx[i], away_pitcher_id], home_advantage[i], params$int_run_2[idx[i]], params$theta_run_2[idx[i]], "negbin"))
  scores$run_3 <- pbsapply(1:n_simulations, function(i) simulate_scores(1, params$att_run_3[idx[i], home_team_id], params$def_run_3[idx[i], away_team_id], params$pitcher_ability[idx[i], away_pitcher_id], home_advantage[i], params$int_run_3[idx[i]], params$theta_run_3[idx[i]], "negbin"))
  scores$run_4 <- pbsapply(1:n_simulations, function(i) simulate_scores(1, params$att_run_4[idx[i], home_team_id], params$def_run_4[idx[i], away_team_id], params$pitcher_ability[idx[i], away_pitcher_id], home_advantage[i], params$int_run_4[idx[i]], NULL, "poisson"))
  
  return(scores)
}

# Function to simulate away team scores
simulate_away_scores <- function(home_team_id, away_team_id, home_pitcher_id, away_pitcher_id, params, n_simulations = 10000) {
  idx <- sample(1:length(params$home_advantage), n_simulations, replace = TRUE)
  
  scores <- data.frame(
    run_1 = numeric(n_simulations),
    run_2 = numeric(n_simulations),
    run_3 = numeric(n_simulations),
    run_4 = numeric(n_simulations)
  )
  
  scores$run_1 <- pbsapply(1:n_simulations, function(i) simulate_scores(0, params$att_run_1[idx[i], away_team_id], params$def_run_1[idx[i], home_team_id], params$pitcher_ability[idx[i], home_pitcher_id], 0, params$int_run_1[idx[i]], params$theta_run_1[idx[i]], "negbin"))
  scores$run_2 <- pbsapply(1:n_simulations, function(i) simulate_scores(0, params$att_run_2[idx[i], away_team_id], params$def_run_2[idx[i], home_team_id], params$pitcher_ability[idx[i], home_pitcher_id], 0, params$int_run_2[idx[i]], params$theta_run_2[idx[i]], "negbin"))
  scores$run_3 <- pbsapply(1:n_simulations, function(i) simulate_scores(0, params$att_run_3[idx[i], away_team_id], params$def_run_3[idx[i], home_team_id], params$pitcher_ability[idx[i], home_pitcher_id], 0, params$int_run_3[idx[i]], params$theta_run_3[idx[i]], "negbin"))
  scores$run_4 <- pbsapply(1:n_simulations, function(i) simulate_scores(0, params$att_run_4[idx[i], away_team_id], params$def_run_4[idx[i], home_team_id], params$pitcher_ability[idx[i], home_pitcher_id], 0, params$int_run_4[idx[i]], NULL, "poisson"))
  
  return(scores)
}

# Function to simulate a full matchup
simulate_matchup <- function(home_team_name, away_team_name, home_pitcher_name, away_pitcher_name, params, team_ids, pitcher_ids, n_simulations = 10000) {
  home_team_id <- get_team_id(home_team_name, team_ids)
  away_team_id <- get_team_id(away_team_name, team_ids)
  home_pitcher_id <- get_team_id(home_pitcher_name, pitcher_ids)
  away_pitcher_id <- get_team_id(away_pitcher_name, pitcher_ids)
  
  # Simulate scores for both teams
  home_scores <- simulate_home_scores(home_team_id, away_team_id, home_pitcher_id, away_pitcher_id, params, n_simulations)
  away_scores <- simulate_away_scores(home_team_id, away_team_id, home_pitcher_id, away_pitcher_id, params, n_simulations)
  
  # Calculate total scores with assigned point values
  home_runs <- home_scores$run_1 + home_scores$run_2 + home_scores$run_3 + home_scores$run_4
  away_runs <- away_scores$run_1 + away_scores$run_2 + away_scores$run_3 + away_scores$run_4
  
  # Data frame to store results
  results <- data.frame(
    home_runs = home_runs,
    away_runs = away_runs
  )
  
  return(results)
}

# Function to simulate an extra inning
simulate_extra_inning <- function(home_team_id, away_team_id, home_pitcher_id, away_pitcher_id, params, scaling_factor) {
  home_scores <- simulate_home_scores(home_team_id, away_team_id, home_pitcher_id, away_pitcher_id, params, 1)
  away_scores <- simulate_away_scores(home_team_id, away_team_id, home_pitcher_id, away_pitcher_id, params, 1)
  
  # Apply scaling factor and round to nearest integer
  home_extra_runs <- round(scaling_factor * (home_scores$run_1 + home_scores$run_2 + home_scores$run_3 + home_scores$run_4))
  away_extra_runs <- round(scaling_factor * (away_scores$run_1 + away_scores$run_2 + away_scores$run_3 + away_scores$run_4))
  
  return(list(home_extra_runs = home_extra_runs, away_extra_runs = away_extra_runs))
}

# Function to simulate full game with extra innings
simulate_full_game <- function(home_team_name, away_team_name, home_pitcher_name, away_pitcher_name, params, team_ids, pitcher_ids, n_simulations = 10000) {
  initial_results <- simulate_matchup(home_team_name, away_team_name, home_pitcher_name, away_pitcher_name, params, team_ids, pitcher_ids, n_simulations)
  
  home_team_id <- get_team_id(home_team_name, team_ids)
  away_team_id <- get_team_id(away_team_name, team_ids)
  home_pitcher_id <- get_team_id(home_pitcher_name, pitcher_ids)
  away_pitcher_id <- get_team_id(away_pitcher_name, pitcher_ids)
  
  scaling_factor <- 0.1111
  
  # Simulate extra innings for tied games
  while (any(initial_results$home_runs == initial_results$away_runs)) {
    tied_indices <- which(initial_results$home_runs == initial_results$away_runs)
    
    for (i in tied_indices) {
      extra_inning_results <- simulate_extra_inning(home_team_id, away_team_id, home_pitcher_id, away_pitcher_id, params, scaling_factor)
      
      initial_results$home_runs[i] <- initial_results$home_runs[i] + extra_inning_results$home_extra_runs
      initial_results$away_runs[i] <- initial_results$away_runs[i] + extra_inning_results$away_extra_runs
    }
  }
  
  return(initial_results)
}

# Function to calculate win probabilities and other metrics
calculate_metrics <- function(results, n_simulations = 10000) {
  home_runs <- results$home_runs
  away_runs <- results$away_runs
  
  # Full game metrics
  home_win_prob <- mean(home_runs > away_runs)
  away_win_prob <- mean(away_runs > home_runs)
  home_team_total <- mean(home_runs)
  away_team_total <- mean(away_runs)
  full_game_total <- mean(home_runs + away_runs)
  home_win_margin <- mean(home_runs - away_runs)
  home_runline_fav <- mean((results$home_runs - results$away_runs) > 1.5)
  away_runline_dog <- mean((results$away_runs - results$home_runs) > -1.5)
  away_runline_fav <- mean((results$away_runs - results$home_runs) > 1.5)
  home_runline_dog <- mean((results$home_runs - results$away_runs) > -1.5)
  home_runline_fav_05 <- mean((results$home_runs - results$away_runs) > 0.5)
  away_runline_dog_05 <- mean((results$away_runs - results$home_runs) > -0.5)
  away_runline_fav_05 <- mean((results$away_runs - results$home_runs) > 0.5)
  home_runline_dog_05 <- mean((results$home_runs - results$away_runs) > -0.5)
  home_runline_fav_25 <- mean((results$home_runs - results$away_runs) > 2.5)
  away_runline_dog_25 <- mean((results$away_runs - results$home_runs) > -2.5)
  away_runline_fav_25 <- mean((results$away_runs - results$home_runs) > 2.5)
  home_runline_dog_25 <- mean((results$home_runs - results$away_runs) > -2.5)
  total_runs_65 <- mean(home_runs + away_runs > 6.5)
  total_runs_75 <- mean(home_runs + away_runs > 7.5)
  total_runs_85 <- mean(home_runs + away_runs > 8.5)
  total_runs_95 <- mean(home_runs + away_runs > 9.5)
  total_runs_105 <- mean(home_runs + away_runs > 10.5)
  total_runs_115 <- mean(home_runs + away_runs > 11.5)
  home_total_runs25 <- mean(home_runs > 2.5)
  away_total_runs25 <- mean(away_runs > 2.5)
  home_total_runs35 <- mean(home_runs > 3.5)
  away_total_runs35 <- mean(away_runs > 3.5)
  home_total_runs45 <- mean(home_runs > 4.5)
  away_total_runs45 <- mean(away_runs > 4.5)
  home_total_runs55 <- mean(home_runs > 5.5)
  away_total_runs55 <- mean(away_runs > 5.5)
  home_total_runs65 <- mean(home_runs > 6.5)
  away_total_runs65 <- mean(away_runs > 6.5)
  home_total_runs75 <- mean(home_runs > 7.5)
  away_total_runs75 <- mean(away_runs > 7.5)
  home_total_runs85 <- mean(home_runs > 8.5)
  away_total_runs85 <- mean(away_runs > 8.5)
  home_total_runs95 <- mean(home_runs > 9.5)
  away_total_runs95 <- mean(away_runs > 9.5)
  home_total_runs105 <- mean(home_runs > 10.5)
  away_total_runs105 <- mean(away_runs > 10.5)
  total_even_runs <- mean((home_runs + away_runs) %% 2 == 0)
  
  
  
  
  # Create a dataframe with metrics and results
  metrics <- data.frame(
    Metric = c("home_win_prob", "away_win_prob", "home_team_total", "away_team_total",
               "full_game_total", "home_win_margin","home_runline_fav",
               "away_runline_dog", "away_runline_fav", "home_runline_dog",
               "home_runline_fav_05", "away_runline_dog_05", "away_runline_fav_05", "home_runline_dog_05",
               "home_runline_fav_25", "away_runline_dog_25", "away_runline_fav_25", "home_runline_dog_25",
               "total_runs_65", "total_runs_75", "total_runs_85", "total_runs_95", "total_runs_105", "total_runs_115",
               "home_total_runs25", "away_total_runs25",
               "home_total_runs35", "away_total_runs35", "home_total_runs45", "away_total_runs45",
               "home_total_runs55", "away_total_runs55", "home_total_runs65", "away_total_runs65",
               "home_total_runs75", "away_total_runs75", "home_total_runs85", "away_total_runs85",
               "home_total_runs95", "away_total_runs95", "home_total_runs105", "away_total_runs105",
               "total_even_runs"),
    Result = c(home_win_prob, away_win_prob, home_team_total, away_team_total,
               full_game_total, home_win_margin, home_runline_fav,
               away_runline_dog, away_runline_fav, home_runline_dog,
               home_runline_fav_05, away_runline_dog_05, away_runline_fav_05, home_runline_dog_05,
               home_runline_fav_25, away_runline_dog_25, away_runline_fav_25, home_runline_dog_25,
               total_runs_65, total_runs_75, total_runs_85, total_runs_95, total_runs_105, total_runs_115,
               home_total_runs25, away_total_runs25,
               home_total_runs35, away_total_runs35, home_total_runs45, away_total_runs45,
               home_total_runs55, away_total_runs55, home_total_runs65, away_total_runs65,
               home_total_runs75, away_total_runs75, home_total_runs85, away_total_runs85,
               home_total_runs95, away_total_runs95, home_total_runs105, away_total_runs105,
               total_even_runs)
  )
  
  return(metrics)
}

# Matchup team and pitcher names
home_team_name <- "Texas Rangers"
away_team_name <- "Atlanta Braves"
home_pitcher_name <- "Kumar Rocker"
away_pitcher_name <- "Grant Holmes"

# building dataframe to pass each team and pitcher name to the simulation
today_games <- bets %>% transmute(
  home_team = ifelse(is.na(teams_home_team_name), "Unknown", teams_home_team_name),
  away_team = ifelse(is.na(teams_away_team_name), "Unknown", teams_away_team_name),
  home_pitcher = ifelse(is.na(home_pitcher), "Unknown", home_pitcher),
  away_pitcher = ifelse(is.na(away_pitcher), "Unknown", away_pitcher)
)

# Simulate matchups with extra innings
#simulated_games <- simulate_full_game(home_team_name, away_team_name, home_pitcher_name, away_pitcher_name, params, team_ids, pitcher_ids, n_simulations = 5000)

# Calculate metrics
#metrics <- calculate_metrics(simulated_games, n_simulations)

# Print metrics
#print(metrics)


# take today's games and simulate them and then calculate the petrics and pivot them so each metrics comes out as a row
## want to have todays games and then be able to join the metrics with them
sim_todays_games <- function(home_team, away_team, home_pitcher, away_pitcher, n_simulations = 10000) {
  results <- simulate_full_game(home_team, away_team, home_pitcher, away_pitcher, params, team_ids, pitcher_ids, n_simulations)
  metrics <- calculate_metrics(results, n_simulations) %>%
    pivot_wider(names_from = Metric, values_from = Result)
  
  return(metrics)
}


x1 <- pmap(list(today_games$home_team,
                today_games$away_team,
                today_games$home_pitcher,
                today_games$away_pitcher),
           sim_todays_games)

# Combine the results into a single dataframe
simulated_games <- bind_rows(x1) %>%
  cbind(.,bets_total_final) %>%
  mutate(sim_home_h2h = 1/home_win_prob,
         sim_away_h2h = 1/away_win_prob) %>% 
  relocate(teams_home_team_name, teams_away_team_name,
           home_pred, away_pred, sim_home_h2h,sim_away_h2h)

day1 <- format(Sys.time() - 60*60*10, "%Y-%m-%d")
