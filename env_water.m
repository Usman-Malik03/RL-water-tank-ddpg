%% 1. Define the Environment Interfaces
% Define the observation specification (3 inputs: integrated error, error, height)
obsInfo = rlNumericSpec([3 1]); 
obsInfo.Name = 'observations';

% Define the action specification (1 output: flow)
actInfo = rlNumericSpec([1 1]); 
actInfo.Name = 'flow';

% Define the environment object using your exact model name
mdl = 'water_tank_system_RL';

% IMPORTANT: In your screenshot, the RL block name is hidden. 
% By default, it is usually 'RL Agent'. If you right-click the block, go to 
% Format -> Show Block Name, you can verify this. 
% If it is named differently, change 'RL Agent' below to match.
agentBlk = [mdl '/RL Agent']; 
env = rlSimulinkEnv(mdl, agentBlk, obsInfo, actInfo);

% Link the custom reset function
env.ResetFcn = @(in)localResetFcn(in);

% Set simulation time parameters
Ts = 1.0;
Tf = 200;
rng(0); % Random seed for reproducibility

%% 2. Create the Critic Network
statePath = [
    featureInputLayer(obsInfo.Dimension(1), 'Name', 'obsInLyr')
    fullyConnectedLayer(50, 'Name', 'CriticStateFC1')
    reluLayer('Name', 'CriticRelu1')
    fullyConnectedLayer(25, 'Name', 'CriticStateFC2')];

actionPath = [
    featureInputLayer(actInfo.Dimension(1), 'Name', 'actInLyr')
    fullyConnectedLayer(25, 'Name', 'CriticActionFC1')];

commonPath = [
    additionLayer(2,'Name', 'add')
    reluLayer('Name','CriticCommonRelu')
    fullyConnectedLayer(1, 'Name', 'CriticOutput')];

criticNetwork = layerGraph();
criticNetwork = addLayers(criticNetwork, statePath);
criticNetwork = addLayers(criticNetwork, actionPath);
criticNetwork = addLayers(criticNetwork, commonPath);
criticNetwork = connectLayers(criticNetwork, 'CriticStateFC2', 'add/in1');
criticNetwork = connectLayers(criticNetwork, 'CriticActionFC1', 'add/in2');

criticOptions = rlRepresentationOptions('LearnRate',1e-03,'GradientThreshold',1);
critic = rlQValueRepresentation(criticNetwork,obsInfo,actInfo,...
    'Observation',{'obsInLyr'},'Action',{'actInLyr'},criticOptions);

%% 3. Create the Actor Network
actorNetwork = [
    featureInputLayer(obsInfo.Dimension(1), 'Name', 'obsInLyr')
    fullyConnectedLayer(3, 'Name', 'ActorFC1')
    tanhLayer('Name', 'ActorTanh1')
    fullyConnectedLayer(actInfo.Dimension(1), 'Name', 'ActorFC2')
    ];

actorOptions = rlRepresentationOptions('LearnRate',1e-04,'GradientThreshold',1);
actor = rlDeterministicActorRepresentation(actorNetwork,obsInfo,actInfo,...
    'Observation',{'obsInLyr'},'Action',{'ActorFC2'},actorOptions);

%% 4. Create the DDPG Agent
agentOptions = rlDDPGAgentOptions(...
    'SampleTime',Ts,...
    'TargetSmoothFactor',1e-3,...
    'DiscountFactor',1.0, ...
    'MiniBatchSize',64, ...
    'ExperienceBufferLength',1e6); 

agentOptions.NoiseOptions.Variance = 0.3;
agentOptions.NoiseOptions.VarianceDecayRate = 1e-5;
agent = rlDDPGAgent(actor, critic, agentOptions);

%% 5. Train the Agent
trainOpts = rlTrainingOptions(...
    'MaxEpisodes', 1000, ...           % <--- CHANGED FROM 5000 TO 30 HERE
    'MaxStepsPerEpisode', 200, ...
    'ScoreAveragingWindowLength', 20, ...
    'Verbose', false, ...
    'Plots', 'training-progress',...
    'StopTrainingCriteria', 'AverageReward',...
    'StopTrainingValue', 800);

% This will open the Training Progress window and begin the simulation
trainingStats = train(agent, env, trainOpts);

%% 6. Validate / Simulate
% Once training is complete (or stopped), run this to see the agent control the model
simOptions = rlSimulationOptions('MaxSteps',200,'StopOnError','on');
experiences = sim(env, agent, simOptions);