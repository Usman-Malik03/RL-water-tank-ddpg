% Extract the simulation data
actionData = experiences.Action.flow;
obsData = experiences.Observation.observations;

% Create the figure
figure;

% Plot 1: The action (water flow command)
subplot(2,1,1);
plot(actionData.Time, squeeze(actionData.Data), 'LineWidth', 1.5);
title('Agent Action: Water Flow Rate');
ylabel('Flow');
grid on;

% Plot 2: The observation (actual water height)
subplot(2,1,2);
plot(obsData.Time, squeeze(obsData.Data(3,:,:)), 'LineWidth', 1.5);
title('System Response: Water Tank Height');
xlabel('Time (s)');
ylabel('Height');
grid on;