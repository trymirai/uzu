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

    pub fn begin(&mut self) -> Result<(), Error> {
        if let Some(meter) = &mut self.meter {
            meter.start()?;
        }
        Ok(())
    }

    pub fn split(&mut self) -> Result<Option<ReplyEnergy>, Error> {
        self.read(PowerMeter::split)
    }

    pub fn finish(&mut self) -> Result<Option<ReplyEnergy>, Error> {
        self.read(PowerMeter::stop)
    }
    fn read(
        &mut self,
        sample: impl FnOnce(&mut PowerMeter) -> Result<PowerReading, KeisokuError>,
    ) -> Result<Option<ReplyEnergy>, Error> {
        let Some(meter) = &mut self.meter else {
            return Ok(None);
        };
        match sample(meter) {
            Ok(reading) => Ok(Some(energy(reading))),
            Err(KeisokuError::PowerReadingUnavailable) => Ok(None),
            Err(error) => Err(error.into()),
        }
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
        recorder.begin().unwrap();
        assert!(recorder.split().unwrap().is_none());
        assert!(recorder.finish().unwrap().is_none());
    }
}
