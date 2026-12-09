mod error;

pub use error::Error;
use keisoku::{KeisokuError, PowerMeter, PowerReading};
use shoji::types::session::chat::ReplyEnergy;

pub struct EnergyRecorder {
    meter: Option<PowerMeter>,
}

impl EnergyRecorder {
    pub fn new(enabled: bool) -> Self {
        Self {
            meter: enabled.then(PowerMeter::new),
        }
    }

    pub fn begin(&mut self) -> Result<EnergyMeasurement<'_>, Error> {
        let mut meter = self.meter.as_mut();
        if let Some(meter) = meter.as_deref_mut() {
            meter.start()?;
        }
        Ok(EnergyMeasurement {
            meter,
        })
    }
}

pub struct EnergyMeasurement<'a> {
    meter: Option<&'a mut PowerMeter>,
}

impl EnergyMeasurement<'_> {
    pub fn split(&mut self) -> Result<Option<ReplyEnergy>, Error> {
        read(self.meter.as_deref_mut(), PowerMeter::split)
    }

    pub fn finish(&mut self) -> Result<Option<ReplyEnergy>, Error> {
        read(self.meter.take(), PowerMeter::stop)
    }
}

impl Drop for EnergyMeasurement<'_> {
    fn drop(&mut self) {
        if let Some(meter) = self.meter.take() {
            meter.cancel();
        }
    }
}

fn read(
    meter: Option<&mut PowerMeter>,
    sample: impl FnOnce(&mut PowerMeter) -> Result<PowerReading, KeisokuError>,
) -> Result<Option<ReplyEnergy>, Error> {
    let Some(meter) = meter else {
        return Ok(None);
    };
    match sample(meter) {
        Ok(reading) => Ok(Some(energy(reading))),
        Err(KeisokuError::PowerReadingUnavailable) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn energy(reading: PowerReading) -> ReplyEnergy {
    match reading {
        PowerReading::Total {
            total,
        } => ReplyEnergy::Total {
            total: total.value() as f64,
        },
        PowerReading::Components {
            cpu,
            gpu,
            ane,
            ram,
        } => ReplyEnergy::Components {
            cpu: cpu.value() as f64,
            gpu: gpu.value() as f64,
            ane: ane.value() as f64,
            dram: ram.value() as f64,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_meter_returns_no_energy() {
        let mut recorder = EnergyRecorder::new(false);
        let mut measurement = recorder.begin().unwrap();
        assert!(measurement.split().unwrap().is_none());
        assert!(measurement.finish().unwrap().is_none());
    }
}
