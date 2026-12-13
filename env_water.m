obsInfo = rlNumericSpec([3 1]);
obsInfo.Name = 'observations';

actInfo = rlNumericSpec([1 1]);
actInfo.Name = 'flow';

mdl = 'water_tank_system_RL';

agentBlk = [mdl '/RL Agent'];
env = rlSimulinkEnv(mdl, agentBlk, obsInfo, actInfo);

env.ResetFcn = @(in)localResetFcn(in);

Ts = 1.0;
Tf = 200;
rng(0);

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

actorNetwork = [
    featureInputLayer(obsInfo.Dimension(1), 'Name', 'obsInLyr')
    fullyConnectedLayer(3, 'Name', 'ActorFC1')
    tanhLayer('Name', 'ActorTanh1')
    fullyConnectedLayer(actInfo.Dimension(1), 'Name', 'ActorFC2')
    ];

actorOptions = rlRepresentationOptions('LearnRate',1e-04,'GradientThreshold',1);
actor = rlDeterministicActorRepresentation(actorNetwork,obsInfo,actInfo,...
    'Observation',{'obsInLyr'},'Action',{'ActorFC2'},actorOptions);

agentOptions = rlDDPGAgentOptions(...
    'SampleTime',Ts,...
    'TargetSmoothFactor',1e-3,...
    'DiscountFactor',1.0, ...
    'MiniBatchSize',64, ...
    'ExperienceBufferLength',1e6);

agentOptions.NoiseOptions.Variance = 0.3;
agentOptions.NoiseOptions.VarianceDecayRate = 1e-5;
agent = rlDDPGAgent(actor, critic, agentOptions);

trainOpts = rlTrainingOptions(...
    'MaxEpisodes', 1000, ...
    'MaxStepsPerEpisode', 200, ...
    'ScoreAveragingWindowLength', 20, ...
    'Verbose', false, ...
    'Plots', 'training-progress',...
    'StopTrainingCriteria', 'AverageReward',...
    'StopTrainingValue', 800);

trainingStats = train(agent, env, trainOpts);

simOptions = rlSimulationOptions('MaxSteps',200,'StopOnError','on');
experiences = sim(env, agent, simOptions);
