function in = localResetFcn(in)
    % Set the model name to match yours exactly
    mdl = 'water_tank_system_RL';
    
    % Randomize reference signal (Desired_water_level)
    blkRef = [mdl '/Desired_water_level'];
    hRef = 3*randn + 10; 
    while hRef <= 0 || hRef >= 20
        hRef = 3*randn + 10;
    end
    in = setBlockParameter(in, blkRef, 'Value', num2str(hRef));

    % Randomize initial water height in the tank
    hInit = 3*randn + 10;
    while hInit <= 0 || hInit >= 20
        hInit = 3*randn + 10;
    end
    
    % Note: This assumes the integrator block INSIDE your 'Water_tank_system' 
    % subsystem is named 'H'. If it's named something else (like 'Integrator'), 
    % change the '/H' below to match it.
    blkPlant = [mdl '/Water_tank_system/H']; 
    in = setBlockParameter(in, blkPlant, 'InitialCondition', num2str(hInit));
end