function in = localResetFcn(in)
    mdl = 'water_tank_system_RL';

    blkRef = [mdl '/Desired_water_level'];
    hRef = 3*randn + 10;
    while hRef <= 0 || hRef >= 20
        hRef = 3*randn + 10;
    end
    in = setBlockParameter(in, blkRef, 'Value', num2str(hRef));

    hInit = 3*randn + 10;
    while hInit <= 0 || hInit >= 20
        hInit = 3*randn + 10;
    end

    blkPlant = [mdl '/Water_tank_system/H'];
    in = setBlockParameter(in, blkPlant, 'InitialCondition', num2str(hInit));
end
