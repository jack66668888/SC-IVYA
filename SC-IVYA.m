function [Destination_fitness, Destination_position, Convergence_curve] = SC_IVYA(N, Max_iteration, lb, ub, dim, fobj)

%% -----------------------------------------------------------------
%% Problem Definition
%% -----------------------------------------------------------------
CostFunction = @(x) fobj(x);
VarMin = lb;         % Variables Lower Bound
VarMax = ub;         % Variables Upper Bound
VarSize = [1 dim];   % Decision Variables Matrix Size

%% -----------------------------------------------------------------
%% SC-IVYA Static Parameters (from paper text)
%% -----------------------------------------------------------------
% MPC (Multi-Population Co-evolution) Parameters
p_exp_ratio = 0.5;                % Ratio of population for exploration
nPop_exp = round(N * p_exp_ratio);
nPop_exploit = N - nPop_exp;

MPC_T_exp_stg = 10;               % Stagnation threshold for P_exp (for Eq. 11)
MPC_F_min = 0.4;                  % Min F value (for Eq. 11)
MPC_F_max = 0.9;                  % Max F value (for Eq. 11)

MPC_T_exploit_stg = 20;           % Stagnation threshold for P_exploit (for Eq. 13, 14, 15)
MPC_c_initial = 0.5;              % Initial c1, c2 (assumed reasonable default)
MPC_c_max = 1.0;                  % Max c1, c2 (assumed reasonable default)
MPC_delta_c = 0.05;               % Step size for c1, c2 (for Eq. 13, 14)

MPC_Te_min = 5;                   % Min info exchange frequency (for Eq. 15)
MPC_Te_max = 15;                  % Max info exchange frequency (for Eq. 15)

MPC_mu_initial = 0.05;            % Initial injection ratio (for Eq. 16)
MPC_mu_max = 0.2;                 % Max injection ratio (for Eq. 16)
MPC_beta = 0.1;                   % Injection ratio adaptation param (for Eq. 16)

% DFR (Dynamic Fusion Ranking) Parameters
DFR_T_stg = 15;                   % Stagnation threshold (for Eq. 9)
DFR_T_div_ratio = 0.20;           % Diversity threshold ratio (for Eq. 9)
DFR_delta_w = 0.02;               % Step size for w (for Eq. 9)

% SAG (Surrogate-Assisted Guidance) Parameters
SAG_Ninit = 50;                   % Min samples to train surrogate (line 341)
SAG_N_cand = 5;                   % Num. of candidates (line 361)
SAG_sigma_c = 0.1 * (VarMax - VarMin); % Perturbation size (Eq. 17)
SAG_phi_min = 0.1;                % Min phi (for Eq. 20)
SAG_phi_max = 0.9;                % Max phi (for Eq. 20)
SAG_k = 5;                        % Decay rate for phi (for Eq. 20)
SAG_Tu_initial = 10;              % Initial retrain frequency (line 368)
SAG_epsilon_pred = 0.01;          % Prediction error threshold (line 368)
SAG_delta_Tu = 5;                 % Step size for T_u (line 369)
SAG_val_split = 0.2;              % 20% of DB for validation

%% -----------------------------------------------------------------
%% SC-IVYA Dynamic Parameters (Initialized)
%% -----------------------------------------------------------------
w = 0.5;                          % DFR weight (Eq. 9)
F = MPC_F_min;                    % MPC-exp scale factor (Eq. 11)
c1 = MPC_c_initial;               % MPC-exploit factor 1 (Eq. 13)
c2 = MPC_c_initial;               % MPC-exploit factor 2 (Eq. 14)
T_e = MPC_Te_max;                 % MPC exchange frequency (Eq. 15)
mu_inject = MPC_mu_initial;       % MPC injection ratio (Eq. 16)
phi = SAG_phi_max;                % SAG step factor (Eq. 20)
T_u = SAG_Tu_initial;             % SAG retrain frequency
T_u_counter = 0;                  % Counter for retraining

%% -----------------------------------------------------------------
%% Stagnation Counters
%% -----------------------------------------------------------------
C_stg = 0;                        % Overall stagnation counter
C_exp_stg = 0;                    % P_exp stagnation counter
C_exploit_stg = 0;                % P_exploit stagnation counter

%% -----------------------------------------------------------------
%% Initialization
%% -----------------------------------------------------------------
% Empty Plant Structure
empty_plant.Position = [];
empty_plant.Cost = [];
empty_plant.Diversity = 0;
empty_plant.FusionRank = 0;

pop = repmat(empty_plant, N, 1);  % Population Array

% Surrogate Database (DB)
% Pre-allocate memory for efficiency
DB.Positions = zeros(N + Max_iteration * N, dim);
DB.Costs = zeros(N + Max_iteration * N, 1);
DB_idx = 1;

surrogate_model = [];             % Surrogate model handle
is_surrogate_trained = false;     % Surrogate model status

% Initialize Population
for i = 1:N
    pop(i).Position = unifrnd(VarMin, VarMax, VarSize);
    pop(i).Cost = CostFunction(pop(i).Position);
    
    % Add initial samples to Database
    DB.Positions(DB_idx, :) = pop(i).Position;
    DB.Costs(DB_idx) = pop(i).Cost;
    DB_idx = DB_idx + 1;
end

% --- Initial DFR (Innovation 1) ---
% Calculate initial ranks and diversities
[pop, D_initial, D_initial_exp] = CalculateFusionRankAndDiversity(pop, w, nPop_exploit);
DFR_T_div = DFR_T_div_ratio * D_initial; % Set diversity threshold (line 272)
D_curr = D_initial;
D_curr_exp = D_initial_exp;

% Sort population by Fusion Rank
[~, SortOrder] = sort([pop.FusionRank]);
pop = pop(SortOrder);

% Store Best Solution (by COST)
[BestCost_Overall, best_cost_idx] = min([pop.Cost]);
BestSol_by_Cost = pop(best_cost_idx);
Convergence_curve = zeros(Max_iteration, 1);
Convergence_curve(1) = BestCost_Overall;

% Store last costs for stagnation checks
Last_BestCost_Overall = BestCost_Overall;
Last_BestCost_exp = min([pop(nPop_exploit+1:N).Cost]);
Last_BestCost_exploit = min([pop(1:nPop_exploit).Cost]);

disp(['Iteration 1: Best Cost = ' num2str(BestCost_Overall)]);

%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% SC-IVYA Main Loop
%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
for it = 2:Max_iteration

    %% -----------------------------------------------------------------
    %% 1. Update Adaptive Parameters (DFR, MPC)
    %% -----------------------------------------------------------------
    
    % --- DFR: Update w (Eq. 9) ---
    global_best_improved = (BestCost_Overall < Last_BestCost_Overall);
    if C_stg >= DFR_T_stg || D_curr < DFR_T_div
        w = max(0, w - DFR_delta_w); % Decrease exploitation pressure
    elseif global_best_improved && D_curr > DFR_T_div
        w = min(1, w + DFR_delta_w); % Increase exploitation pressure
    end
    
    % --- MPC: Split Population (Exploit = Best, Exp = Rest) ---
    % P_exploit gets the individuals with the best FusionRank
    pop_exploit = pop(1:nPop_exploit);
    pop_exp = pop(nPop_exploit+1:N);
    
    % Get guide solutions
    I_best_pos = BestSol_by_Cost.Position; % Overall best position by cost
    [exp_best_cost, exp_best_idx] = min([pop_exp.Cost]);
    I_exp_best_pos = pop_exp(exp_best_idx).Position;
    
    % --- MPC: Update F (Eq. 11) ---
    if exp_best_cost < Last_BestCost_exp
        C_exp_stg = 0; % Reset stagnation
        Last_BestCost_exp = exp_best_cost;
    else
        C_exp_stg = C_exp_stg + 1;
    end
    
    if C_exp_stg >= MPC_T_exp_stg
        F = MPC_F_max;
    else
        F = MPC_F_min + (MPC_F_max - MPC_F_min) * (C_exp_stg / MPC_T_exp_stg)^2;
    end

    % --- MPC: Update c1, c2, T_e, mu_inject (Eq. 13, 14, 15, 16) ---
    [exploit_best_cost, ~] = min([pop_exploit.Cost]);
    if exploit_best_cost < Last_BestCost_exploit
        C_exploit_stg = 0; % Reset stagnation
        Last_BestCost_exploit = exploit_best_cost;
    else
        C_exploit_stg = C_exploit_stg + 1;
    end
    
    % Update c1 (Eq. 13)
    c1 = min(MPC_c_max, MPC_c_initial + MPC_delta_c * (C_exploit_stg / MPC_T_exploit_stg));
    % Update c2 (Eq. 14)
    c2 = min(MPC_c_max, MPC_c_initial + MPC_delta_c * (C_exploit_stg / MPC_T_exploit_stg));
    
    % Update T_e (Eq. 15)
    T_e = round(MPC_Te_max - (MPC_Te_max - MPC_Te_min) * (C_exploit_stg / MPC_T_exploit_stg));
    T_e = max(MPC_Te_min, T_e); % Ensure T_e does not go below min
    
    % Update mu_inject (Eq. 16)
    mu_inject = min(MPC_mu_max, MPC_mu_initial + MPC_beta * (1 - (D_curr_exp / D_initial_exp)));
    
    %% -----------------------------------------------------------------
    %% 2. MPC: Information Exchange
    %% -----------------------------------------------------------------
    if mod(it, T_e) == 0
        % 1. Migration: P_exp best replaces P_exploit worst (by cost)
        [~, worst_exploit_idx] = max([pop_exploit.Cost]);
        pop_exploit(worst_exploit_idx) = pop_exp(exp_best_idx);
        
        % 2. Injection: Random P_exploit replace worst P_exp (by cost)
        n_inject = round(mu_inject * nPop_exp);
        if n_inject > 0
            [~, worst_exp_indices] = sort([pop_exp.Cost], 'descend');
            rand_exploit_indices = randperm(nPop_exploit, n_inject);
            
            pop_exp(worst_exp_indices(1:n_inject)) = pop_exploit(rand_exploit_indices);
        end
    end

    %% -----------------------------------------------------------------
    %% 3. SAG: Train/Retrain Surrogate Model
    %% -----------------------------------------------------------------
    train_model = false;
    current_DB_size = DB_idx - 1;
    avg_pred_std = 0; % Default value
    
    if ~is_surrogate_trained && current_DB_size >= SAG_Ninit
        train_model = true;
        disp(['Iteration ' num2str(it) ': Initial surrogate training (N=' num2str(current_DB_size) ')...']);
    elseif is_surrogate_trained && T_u_counter >= T_u
        train_model = true;
        disp(['Iteration ' num2str(it) ': Retraining surrogate (T_u=' num2str(T_u) ')...']);
    end
    
    if train_model
        % Use GPR to get prediction standard deviation
        try
            % Split DB into training and validation
            nVal = min(max(1, round(SAG_val_split * current_DB_size)), current_DB_size-1);
            val_idx = (current_DB_size - nVal + 1) : current_DB_size;
            train_idx = 1 : (current_DB_size - nVal);

            surrogate_model = fitrgp(DB.Positions(train_idx, :), DB.Costs(train_idx), ...
                                     'KernelFunction', 'rationalquadratic', ...
                                     'BasisFunction', 'constant', ...
                                     'Sigma', 1e-3, 'Standardize', true);

            [y_pred, y_std] = predict(surrogate_model, DB.Positions(val_idx, :));
            
            avg_error = mean(abs(y_pred - DB.Costs(val_idx)));
            avg_pred_std = mean(y_std); % For Eq. 20
            
            is_surrogate_trained = true;
            T_u_counter = 0; % Reset counter
            
            % Adapt T_u (lines 366-369)
            if avg_error > SAG_epsilon_pred
                T_u = max(1, T_u - SAG_delta_Tu); % Shorten
            else
                T_u = T_u + SAG_delta_Tu; % Extend
            end
            
        catch E
            % Handle potential training failure
            disp(['Warning: Surrogate model training failed. ' E.message]);
            is_surrogate_trained = false;
        end
    elseif is_surrogate_trained
        T_u_counter = T_u_counter + 1;
    end
    
    % --- SAG: Update phi (Eq. 20) ---
    if is_surrogate_trained
        phi = max(SAG_phi_min, SAG_phi_max * exp(-SAG_k * avg_pred_std));
    else
        phi = SAG_phi_max; % Default to larger step if model fails
    end
    
    %% -----------------------------------------------------------------
    %% 4. Generate New Solutions
    %% -----------------------------------------------------------------
    
    newpop_exp = repmat(empty_plant, nPop_exp, 1);
    newpop_exploit = repmat(empty_plant, nPop_exploit, 1);

    % --- MPC: P_exp Generation (Eq. 10) ---
    for i = 1:nPop_exp
        % Select three distinct random individuals from the whole pop
        idx = randperm(N, 3); 
        P_r1 = pop(idx(1)).Position;
        P_r2 = pop(idx(2)).Position;
        P_r3 = pop(idx(3)).Position;
        
        % Eq. 10: Differential perturbation
        newsol_pos = P_r1 + F * (P_r2 - P_r3);
        
        newsol_pos = max(newsol_pos, VarMin);
        newsol_pos = min(newsol_pos, VarMax);
        
        newpop_exp(i).Position = newsol_pos;
        newpop_exp(i).Cost = CostFunction(newpop_exp(i).Position);
        
        % Add to database
        DB.Positions(DB_idx, :) = newpop_exp(i).Position;
        DB.Costs(DB_idx) = newpop_exp(i).Cost;
        DB_idx = DB_idx + 1;
    end
    
    % --- MPC/SAG: P_exploit Generation ---
    for i = 1:nPop_exploit
        P_parent = pop_exploit(i).Position;
        
        if is_surrogate_trained
            % --- SAG Strategy (Eq. 17, 18, 19) ---
            % 1. Generate candidates (Eq. 17)
            Candidates_pos = P_parent + SAG_sigma_c .* randn(SAG_N_cand, dim);
            Candidates_pos = max(Candidates_pos, VarMin);
            Candidates_pos = min(Candidates_pos, VarMax);
            
            % 2. Predict costs (Eq. 18)
            Candidates_cost_pred = predict(surrogate_model, Candidates_pos);
            
            % 3. Find best candidate I* (Eq. 18)
            [~, best_cand_idx] = min(Candidates_cost_pred);
            I_star = Candidates_pos(best_cand_idx, :);
            
            % 4. Generate new solution (Eq. 19)
            newsol_pos = P_parent + phi * (I_star - P_parent);
            
        else
            % --- Fallback to MPC Strategy (Eq. 12) ---
            newsol_pos = P_parent ...
                         + c1 * rand * (I_best_pos - P_parent) ...
                         + c2 * rand * (I_exp_best_pos - P_parent);
        end
        
        newsol_pos = max(newsol_pos, VarMin);
        newsol_pos = min(newsol_pos, VarMax);
        
        newpop_exploit(i).Position = newsol_pos;
        newpop_exploit(i).Cost = CostFunction(newpop_exploit(i).Position);
        
        % Add to database
        DB.Positions(DB_idx, :) = newpop_exploit(i).Position;
        DB.Costs(DB_idx) = newpop_exploit(i).Cost;
        DB_idx = DB_idx + 1;
    end

    %% -----------------------------------------------------------------
    %% 5. DFR: Selection
    %% -----------------------------------------------------------------
    
    % Merge parent and offspring populations
    merged_pop = [pop; newpop_exp; newpop_exploit];
    
    % Calculate new ranks and diversities
    [merged_pop, D_curr, D_curr_exp] = CalculateFusionRankAndDiversity(merged_pop, w, nPop_exploit);
    
    % Sort by Fusion Rank
    [~, SortOrder] = sort([merged_pop.FusionRank]);
    pop = merged_pop(SortOrder);
    
    % Elitist Selection
    if numel(pop) > N
        pop = pop(1:N);
    end

    %% -----------------------------------------------------------------
    %% 6. Update Bests and Counters
    %% -----------------------------------------------------------------
    
    Last_BestCost_Overall = BestCost_Overall; % Store cost from start of iteration
    
    [current_best_cost, best_cost_idx] = min([pop.Cost]);
    
    if current_best_cost < BestCost_Overall
        BestCost_Overall = current_best_cost;
        BestSol_by_Cost = pop(best_cost_idx);
        C_stg = 0; % Reset overall stagnation
    else
        C_stg = C_stg + 1;
    end
    
    Convergence_curve(it) = BestCost_Overall;

    % Display Iteration Information
    disp(['Iteration ' num2str(it) ': Best Cost = ' num2str(BestCost_Overall) ...
          ' | w = ' num2str(w,2) ...
          ' | F = ' num2str(F,2) ...
          ' | T_u = ' num2str(T_u) ...
          ' | phi = ' num2str(phi,2)]);

end

%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Results
%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
[Destination_fitness, final_best_idx] = min([pop.Cost]);
Destination_position = pop(final_best_idx).Position;

end

%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Helper Function: Dynamic Fusion Ranking (DFR)
%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% This function implements Eq. 6, 7, 8
function [pop_out, D_curr, D_curr_exp] = CalculateFusionRankAndDiversity(pop_in, w, nPop_exploit)
    
    nPop_in = numel(pop_in);
    pop_out = pop_in;
    
    if nPop_in == 0
        D_curr = 0;
        D_curr_exp = 0;
        return;
    end
    
    % Get all positions and costs
    Positions = zeros(nPop_in, size(pop_in(1).Position, 2));
    Costs = zeros(nPop_in, 1);
    for i = 1:nPop_in
        Positions(i,:) = pop_in(i).Position;
        Costs(i) = pop_in(i).Cost;
    end

    % 1. Calculate Centroid (Eq. 6)
    Centroid = mean(Positions, 1);
    
    % 2. Calculate Diversity Score D(Ii) (Eq. 7)
    Diversities = pdist2(Positions, Centroid, 'euclidean');
    
    % Calculate current population diversity
    D_curr = mean(Diversities);
    
    % Calculate current P_exp diversity (for Eq. 16)
    % Assumes P_exploit are first nPop_exploit, P_exp are the rest
    if nPop_in > nPop_exploit
        D_curr_exp = mean(Diversities(nPop_exploit+1:end));
    else
        D_curr_exp = 0; % Handle edge case during init
    end
    
    % 3. Get Fitness Rank (ascending)
    [~, Rank_fit_sorted_indices] = sort(Costs, 'ascend');
    
    % 4. Get Diversity Rank (descending)
    [~, Rank_div_sorted_indices] = sort(Diversities, 'descend');

    % Create inverse mapping for ranks (O(N))
    Rank_fit = zeros(nPop_in, 1);
    Rank_div = zeros(nPop_in, 1);
    for i = 1:nPop_in
        Rank_fit(Rank_fit_sorted_indices(i)) = i;
        Rank_div(Rank_div_sorted_indices(i)) = i;
    end

    % 5. Calculate Fusion Rank (Eq. 8)
    for i = 1:nPop_in
        pop_out(i).Diversity = Diversities(i);
        pop_out(i).FusionRank = (w * Rank_fit(i)) + ((1-w) * Rank_div(i));
    end
end
