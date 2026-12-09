use crate::{error::KeisokuError, units::Joules};

pub enum PowerReading {
    Total {
        total: Joules,
    },
    Components {
        cpu: Joules,
        gpu: Joules,
        ane: Joules,
        ram: Joules,
    },
}

pub struct PowerMeter {
    inner: inner::Inner,
}

impl PowerMeter {
    pub fn new() -> Self {
        Self {
            inner: inner::Inner::new(),
        }
    }

    pub fn start(&mut self) -> Result<(), KeisokuError> {
        self.inner.start()
    }

    pub fn split(&mut self) -> Result<PowerReading, KeisokuError> {
        self.inner.split()
    }

    pub fn stop(&mut self) -> Result<PowerReading, KeisokuError> {
        self.inner.stop()
    }

    /// Discard the current interval and stop any active sampling.
    pub fn cancel(&mut self) {
        self.inner.cancel();
    }
}

impl Default for PowerMeter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(target_os = "macos")]
mod inner {
    use std::{
        sync::mpsc::{self, Receiver, Sender},
        thread::{self, JoinHandle},
    };

    use super::{KeisokuError, PowerReading};
    use crate::{
        Device, Select,
        device::IntervalHandle,
        marker::{Ane, Cpu, EnergyRail, Gpu, Ram, Sample},
    };

    type Rails = Select![EnergyRail<Cpu>, EnergyRail<Gpu>, EnergyRail<Ane>, EnergyRail<Ram>];

    enum Command {
        Start(Sender<()>),
        Split(Sender<Result<PowerReading, KeisokuError>>),
        Stop(Sender<Result<PowerReading, KeisokuError>>),
        Cancel,
    }

    struct Sampler {
        commands: Sender<Command>,
        worker: JoinHandle<()>,
    }

    #[derive(Default)]
    pub struct Inner {
        sampler: Option<Sampler>,
    }

    impl Inner {
        pub fn new() -> Self {
            Self::default()
        }

        pub fn start(&mut self) -> Result<(), KeisokuError> {
            let sampler = match &mut self.sampler {
                Some(sampler) => sampler,
                slot @ None => slot.insert(Sampler::spawn()?),
            };
            sampler.request(Command::Start)
        }

        pub fn split(&mut self) -> Result<PowerReading, KeisokuError> {
            self.sampler()?.request(Command::Split)?
        }

        pub fn stop(&mut self) -> Result<PowerReading, KeisokuError> {
            self.sampler()?.request(Command::Stop)?
        }

        pub fn cancel(&mut self) {
            if let Some(sampler) = &self.sampler {
                let _ = sampler.commands.send(Command::Cancel);
            }
        }

        fn sampler(&self) -> Result<&Sampler, KeisokuError> {
            self.sampler.as_ref().ok_or(KeisokuError::PowerMeterNotStarted)
        }
    }

    impl Drop for Inner {
        fn drop(&mut self) {
            if let Some(Sampler {
                commands,
                worker,
            }) = self.sampler.take()
            {
                drop(commands);
                let _ = worker.join();
            }
        }
    }

    impl Sampler {
        fn spawn() -> Result<Self, KeisokuError> {
            let (commands, receiver) = mpsc::channel();
            let worker = thread::Builder::new()
                .name("uzu-energy".into())
                .spawn(move || run(receiver))
                .map_err(KeisokuError::SamplingTaskSpawn)?;
            Ok(Self {
                commands,
                worker,
            })
        }

        fn request<T>(
            &self,
            command: impl FnOnce(Sender<T>) -> Command,
        ) -> Result<T, KeisokuError> {
            let (response, receiver) = mpsc::channel();
            self.commands.send(command(response)).map_err(|_| KeisokuError::SamplingTaskDisconnected)?;
            receiver.recv().map_err(|_| KeisokuError::SamplingTaskDisconnected)
        }
    }

    fn run(commands: Receiver<Command>) {
        let mut handle: Option<IntervalHandle<Rails>> = None;
        while let Ok(command) = commands.recv() {
            match command {
                Command::Start(response) => {
                    let handle = match &mut handle {
                        Some(handle) if handle.is_available() => handle,
                        slot => slot.insert(Device::interval_measurement()),
                    };
                    handle.start();
                    let _ = response.send(());
                },
                Command::Split(response) => {
                    let _ = response.send(reading(&mut handle, IntervalHandle::split));
                },
                Command::Stop(response) => {
                    let _ = response.send(reading(&mut handle, IntervalHandle::stop));
                },
                Command::Cancel => {
                    if let Some(handle) = &mut handle {
                        handle.cancel();
                    }
                },
            }
        }
    }

    fn reading(
        handle: &mut Option<IntervalHandle<Rails>>,
        sample: impl FnOnce(&mut IntervalHandle<Rails>) -> Option<Sample<Rails>>,
    ) -> Result<PowerReading, KeisokuError> {
        let handle = handle.as_mut().filter(|handle| handle.is_active()).ok_or(KeisokuError::PowerMeterNotStarted)?;
        let sample = sample(handle).ok_or(KeisokuError::PowerReadingUnavailable)?;
        Ok(PowerReading::Components {
            cpu: *sample.get::<EnergyRail<Cpu>>(),
            gpu: *sample.get::<EnergyRail<Gpu>>(),
            ane: *sample.get::<EnergyRail<Ane>>(),
            ram: *sample.get::<EnergyRail<Ram>>(),
        })
    }
}

#[cfg(target_os = "ios")]
mod inner {
    use std::{
        sync::mpsc,
        thread::{self, JoinHandle},
        time::{Duration, Instant},
    };

    use super::{KeisokuError, PowerReading};
    use crate::{Device, units::Joules};

    const SAMPLE_INTERVAL: Duration = Duration::from_millis(100);

    enum Command {
        Split {
            boundary: Instant,
            response: mpsc::Sender<Result<PowerReading, KeisokuError>>,
        },
        Stop {
            boundary: Instant,
            response: mpsc::Sender<Result<PowerReading, KeisokuError>>,
        },
    }

    struct Sampler {
        commands: mpsc::Sender<Command>,
        worker: JoinHandle<()>,
    }

    pub struct Inner {
        sampler: Option<Sampler>,
    }

    impl Inner {
        pub fn new() -> Self {
            Self {
                sampler: None,
            }
        }

        pub fn start(&mut self) -> Result<(), KeisokuError> {
            if let Some(sampler) = self.sampler.take() {
                sampler.shutdown()?;
            }
            let (commands, receiver) = mpsc::channel();
            let worker = thread::spawn(move || run(receiver));
            self.sampler = Some(Sampler {
                commands,
                worker,
            });
            Ok(())
        }

        pub fn split(&mut self) -> Result<PowerReading, KeisokuError> {
            self.sampler.as_ref().ok_or(KeisokuError::PowerMeterNotStarted)?.split()
        }

        pub fn stop(&mut self) -> Result<PowerReading, KeisokuError> {
            self.sampler.take().ok_or(KeisokuError::PowerMeterNotStarted)?.stop()
        }

        pub fn cancel(&mut self) {
            if let Some(sampler) = self.sampler.take() {
                let _ = sampler.shutdown();
            }
        }
    }

    impl Sampler {
        fn split(&self) -> Result<PowerReading, KeisokuError> {
            let (response, receiver) = mpsc::channel();
            self.commands
                .send(Command::Split {
                    boundary: Instant::now(),
                    response,
                })
                .map_err(|_| KeisokuError::SamplingTaskDisconnected)?;
            receive_reading(receiver)
        }

        fn stop(self) -> Result<PowerReading, KeisokuError> {
            let (response, receiver) = mpsc::channel();
            let reading = self
                .commands
                .send(Command::Stop {
                    boundary: Instant::now(),
                    response,
                })
                .map_err(|_| KeisokuError::SamplingTaskDisconnected)
                .and_then(|()| receive_reading(receiver));
            self.worker.join().map_err(|_| KeisokuError::SamplingTaskPanicked)?;
            reading
        }

        fn shutdown(self) -> Result<(), KeisokuError> {
            drop(self.commands);
            self.worker.join().map_err(|_| KeisokuError::SamplingTaskPanicked)
        }
    }

    fn run(commands: mpsc::Receiver<Command>) {
        let mut device = Device::new();
        let mut joules = None;
        let mut last_sample = Instant::now();

        loop {
            match commands.recv_timeout(SAMPLE_INTERVAL) {
                Ok(Command::Split {
                    boundary,
                    response,
                }) => {
                    sample(&mut device, &mut joules, &mut last_sample, boundary);
                    let _ = response.send(reading(joules.take()));
                },
                Ok(Command::Stop {
                    boundary,
                    response,
                }) => {
                    sample(&mut device, &mut joules, &mut last_sample, boundary);
                    let _ = response.send(reading(joules));
                    break;
                },
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    sample(&mut device, &mut joules, &mut last_sample, Instant::now());
                },
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    }

    fn sample(
        device: &mut Device,
        joules: &mut Option<f64>,
        last_sample: &mut Instant,
        boundary: Instant,
    ) {
        let elapsed = boundary.saturating_duration_since(*last_sample);
        *last_sample = (*last_sample).max(boundary);
        if let Some(energy) = device.rail_energy(elapsed) {
            *joules.get_or_insert(0.0) += f64::from(energy.value());
        }
    }

    fn reading(joules: Option<f64>) -> Result<PowerReading, KeisokuError> {
        joules
            .map(|joules| PowerReading::Total {
                total: Joules(joules as f32),
            })
            .ok_or(KeisokuError::PowerReadingUnavailable)
    }

    fn receive_reading(
        receiver: mpsc::Receiver<Result<PowerReading, KeisokuError>>
    ) -> Result<PowerReading, KeisokuError> {
        receiver.recv().map_err(|_| KeisokuError::SamplingTaskDisconnected)?
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn meter_supports_repeated_intervals_and_cancellation_across_threads() {
        let mut meter = PowerMeter::new();
        meter.start().unwrap();

        let mut meter = std::thread::spawn(move || {
            assert!(matches!(
                meter.split(),
                Ok(PowerReading::Components { .. }) | Err(KeisokuError::PowerReadingUnavailable)
            ));
            meter.cancel();
            assert!(matches!(meter.stop(), Err(KeisokuError::PowerMeterNotStarted)));
            meter
        })
        .join()
        .unwrap();

        meter.start().unwrap();
        assert!(matches!(
            meter.stop(),
            Ok(PowerReading::Components { .. }) | Err(KeisokuError::PowerReadingUnavailable)
        ));
    }
}
