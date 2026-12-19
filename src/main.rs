use ash::{Entry, vk};
use std::{io::Cursor, mem::size_of, time::Instant};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{ElementState, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    raw_window_handle::{HasDisplayHandle, HasWindowHandle},
    window::{Fullscreen, Window, WindowId},
};

const SPEED: f32 = 300.0;
const JUMP: f32 = -550.0;
const GRAVITY: f32 = 1500.0;
const SIZE: f32 = 40.0;
const GROUND_H: f32 = 60.0;
const LEVEL_W: f32 = 4000.0;
const BULLET_SPEED: f32 = 700.0;
const BULLET_W: f32 = 12.0;
const BULLET_H: f32 = 6.0;
const ENEMY_SPEED: f32 = 90.0;
const ENEMY_HP: i32 = 3;

type Quad = ([f32; 4], [f32; 4]); // (x, y, w, h), (r, g, b, a)

#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    rect: [f32; 4],
    color: [f32; 4],
    screen: [f32; 2],
}

fn shader_module(device: &ash::Device, bytes: &[u8]) -> vk::ShaderModule {
    let code = ash::util::read_spv(&mut Cursor::new(bytes)).unwrap();
    unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }
        .unwrap()
}

// ======================= Vulkan =======================

struct Gfx {
    _entry: Entry,
    _instance: ash::Instance,
    surface: vk::SurfaceKHR,
    surface_loader: ash::khr::surface::Instance,
    pdev: vk::PhysicalDevice,
    format: vk::SurfaceFormatKHR,
    device: ash::Device,
    queue: vk::Queue,
    sc_loader: ash::khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    render_done: Vec<vk::Semaphore>,
    range: vk::ImageSubresourceRange,
    extent: vk::Extent2D,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    cmd: vk::CommandBuffer,
    image_available: vk::Semaphore,
    fence: vk::Fence,
    sw: f32,
    sh: f32,
    dirty: bool,           // swapchain must be rebuilt
    built_for: (u32, u32), // window size the swapchain was built for
}

impl Gfx {
    fn new(window: &Window) -> Self {
        // ---------- Instance + surface ----------
        let entry = unsafe { Entry::load().unwrap() };
        let display = window.display_handle().unwrap().as_raw();
        let wnd = window.window_handle().unwrap().as_raw();
        let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let exts = ash_window::enumerate_required_extensions(display).unwrap();
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default()
                    .application_info(&app_info)
                    .enabled_extension_names(exts),
                None,
            )
        }
        .unwrap();
        let surface =
            unsafe { ash_window::create_surface(&entry, &instance, display, wnd, None) }.unwrap();
        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);

        // ---------- Physical device + queue family ----------
        let (pdev, qfam) = unsafe { instance.enumerate_physical_devices() }
            .unwrap()
            .into_iter()
            .find_map(|p| {
                unsafe { instance.get_physical_device_queue_family_properties(p) }
                    .iter()
                    .enumerate()
                    .find_map(|(i, q)| {
                        let ok = q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                            && unsafe {
                                surface_loader
                                    .get_physical_device_surface_support(p, i as u32, surface)
                            }
                            .unwrap();
                        ok.then_some((p, i as u32))
                    })
            })
            .expect("no suitable GPU");

        // ---------- Logical device (Vulkan 1.3 dynamic rendering) ----------
        let prio = [1.0];
        let qinfo = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qfam)
            .queue_priorities(&prio)];
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let dev_exts = [ash::khr::swapchain::NAME.as_ptr()];
        let device = unsafe {
            instance.create_device(
                pdev,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&qinfo)
                    .enabled_extension_names(&dev_exts)
                    .push_next(&mut f13),
                None,
            )
        }
        .unwrap();
        let queue = unsafe { device.get_device_queue(qfam, 0) };

        // ---------- Swapchain loader + format (swapchain itself is built below) ----------
        let formats =
            unsafe { surface_loader.get_physical_device_surface_formats(pdev, surface) }.unwrap();
        let format = formats
            .iter()
            .copied()
            .find(|f| f.format == vk::Format::B8G8R8A8_UNORM)
            .unwrap_or(formats[0]);
        let sc_loader = ash::khr::swapchain::Device::new(&instance, &device);
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        // ---------- Pipeline ----------
        let vs = shader_module(&device, include_bytes!("../shaders/quad.vert.spv"));
        let fs = shader_module(&device, include_bytes!("../shaders/quad.frag.spv"));
        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(size_of::<Push>() as u32)];
        let layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_range),
                None,
            )
        }
        .unwrap();

        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs)
                .name(c"main"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_STRIP);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let msaa = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_att = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let color_formats = [format.format];
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);

        let pipeline = unsafe {
            device.create_graphics_pipelines(
                vk::PipelineCache::null(),
                &[vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages)
                    .vertex_input_state(&vertex_input)
                    .input_assembly_state(&assembly)
                    .viewport_state(&viewport_state)
                    .rasterization_state(&raster)
                    .multisample_state(&msaa)
                    .color_blend_state(&blend)
                    .dynamic_state(&dynamic)
                    .layout(layout)
                    .push_next(&mut rendering)],
                None,
            )
        }
        .unwrap()[0];

        // ---------- Commands + sync ----------
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qfam)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];
        let image_available =
            unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }.unwrap();
        let fence = unsafe {
            device.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None,
            )
        }
        .unwrap();

        let mut gfx = Self {
            _entry: entry,
            _instance: instance,
            surface,
            surface_loader,
            pdev,
            format,
            device,
            queue,
            sc_loader,
            swapchain: vk::SwapchainKHR::null(),
            images: Vec::new(),
            views: Vec::new(),
            render_done: Vec::new(),
            range,
            extent: vk::Extent2D::default(),
            layout,
            pipeline,
            cmd,
            image_available,
            fence,
            sw: 0.0,
            sh: 0.0,
            dirty: false,
            built_for: (0, 0),
        };
        gfx.build_swapchain(window.inner_size());
        gfx
    }

    /// (Re)creates the swapchain and everything that depends on it.
    fn build_swapchain(&mut self, size: PhysicalSize<u32>) {
        unsafe {
            self.device.device_wait_idle().unwrap();

            let caps = self
                .surface_loader
                .get_physical_device_surface_capabilities(self.pdev, self.surface)
                .unwrap();
            let extent = if caps.current_extent.width != u32::MAX {
                caps.current_extent
            } else {
                vk::Extent2D {
                    width: size
                        .width
                        .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                    height: size
                        .height
                        .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
                }
            };
            if extent.width == 0 || extent.height == 0 {
                self.dirty = true; // minimized: try again later
                return;
            }

            // throw away everything that depends on the old swapchain
            for &v in &self.views {
                self.device.destroy_image_view(v, None);
            }
            for &s in &self.render_done {
                self.device.destroy_semaphore(s, None);
            }

            let max_imgs = if caps.max_image_count > 0 {
                caps.max_image_count
            } else {
                u32::MAX
            };
            let old = self.swapchain;
            self.swapchain = self
                .sc_loader
                .create_swapchain(
                    &vk::SwapchainCreateInfoKHR::default()
                        .surface(self.surface)
                        .min_image_count((caps.min_image_count + 1).min(max_imgs))
                        .image_format(self.format.format)
                        .image_color_space(self.format.color_space)
                        .image_extent(extent)
                        .image_array_layers(1)
                        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                        .pre_transform(caps.current_transform)
                        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                        .present_mode(vk::PresentModeKHR::FIFO)
                        .clipped(true)
                        .old_swapchain(old),
                    None,
                )
                .unwrap();
            if old != vk::SwapchainKHR::null() {
                self.sc_loader.destroy_swapchain(old, None);
            }

            self.images = self.sc_loader.get_swapchain_images(self.swapchain).unwrap();
            self.views = self
                .images
                .iter()
                .map(|&img| {
                    self.device
                        .create_image_view(
                            &vk::ImageViewCreateInfo::default()
                                .image(img)
                                .view_type(vk::ImageViewType::TYPE_2D)
                                .format(self.format.format)
                                .subresource_range(self.range),
                            None,
                        )
                        .unwrap()
                })
                .collect();
            let sem_info = vk::SemaphoreCreateInfo::default();
            self.render_done = self
                .images
                .iter()
                .map(|_| self.device.create_semaphore(&sem_info, None).unwrap())
                .collect();

            self.extent = extent;
            self.sw = extent.width as f32;
            self.sh = extent.height as f32;
            self.built_for = (size.width, size.height);
            self.dirty = false;
        }
    }

    /// Draws one frame. Returns true if the swapchain needs to be rebuilt.
    fn draw(&self, quads: &[Quad]) -> bool {
        let (device, cmd, range) = (&self.device, self.cmd, self.range);
        let (sw, sh, extent) = (self.sw, self.sh, self.extent);
        let push_stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;

        unsafe {
            device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .unwrap();
            let idx = match self.sc_loader.acquire_next_image(
                self.swapchain,
                u64::MAX,
                self.image_available,
                vk::Fence::null(),
            ) {
                Ok((idx, _suboptimal)) => idx,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return true,
                Err(e) => panic!("acquire_next_image: {e:?}"),
            };
            device.reset_fences(&[self.fence]).unwrap();
            let i = idx as usize;

            device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .unwrap();
            device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .unwrap();

            let barrier = |old, new, src, dst| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(old)
                    .new_layout(new)
                    .src_access_mask(src)
                    .dst_access_mask(dst)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(self.images[i])
                    .subresource_range(range)
            };

            // UNDEFINED -> COLOR_ATTACHMENT
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                )],
            );

            let color_att = [vk::RenderingAttachmentInfo::default()
                .image_view(self.views[i])
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.53, 0.81, 0.92, 1.0],
                    },
                })];
            device.cmd_begin_rendering(
                cmd,
                &vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent,
                    })
                    .layer_count(1)
                    .color_attachments(&color_att),
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: sw,
                    height: sh,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            device.cmd_set_scissor(
                cmd,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent,
                }],
            );

            let quad = |rect: [f32; 4], color: [f32; 4]| {
                let push = Push {
                    rect,
                    color,
                    screen: [sw, sh],
                };
                let bytes = std::slice::from_raw_parts(
                    &push as *const Push as *const u8,
                    size_of::<Push>(),
                );
                device.cmd_push_constants(cmd, self.layout, push_stages, 0, bytes);
                device.cmd_draw(cmd, 4, 1, 0, 0);
            };
            for (rect, color) in quads {
                quad(*rect, *color);
            }

            device.cmd_end_rendering(cmd);

            // COLOR_ATTACHMENT -> PRESENT
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::empty(),
                )],
            );
            device.end_command_buffer(cmd).unwrap();

            let wait = [self.image_available];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let cmds = [cmd];
            let signal = [self.render_done[i]];
            device
                .queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default()
                        .wait_semaphores(&wait)
                        .wait_dst_stage_mask(&wait_stages)
                        .command_buffers(&cmds)
                        .signal_semaphores(&signal)],
                    self.fence,
                )
                .unwrap();

            let swapchains = [self.swapchain];
            let indices = [idx];
            match self.sc_loader.queue_present(
                self.queue,
                &vk::PresentInfoKHR::default()
                    .wait_semaphores(&signal)
                    .swapchains(&swapchains)
                    .image_indices(&indices),
            ) {
                Ok(false) => false,
                Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => true,
                Err(e) => panic!("queue_present: {e:?}"),
            }
        }
    }
}

// ======================= Game =======================

#[derive(Clone, Copy)]
struct Rect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

fn overlap(a: &Rect, b: &Rect) -> bool {
    a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y
}

struct Obstacle {
    x: f32,
    w: f32,
    h: f32,
}
impl Obstacle {
    fn rect(&self, ground_top: f32) -> Rect {
        Rect {
            x: self.x,
            y: ground_top - self.h,
            w: self.w,
            h: self.h,
        }
    }
}

struct Enemy {
    x: f32,
    min: f32,
    max: f32,
    dir: f32,
    hp: i32,
}
impl Enemy {
    fn rect(&self, ground_top: f32) -> Rect {
        Rect {
            x: self.x,
            y: ground_top - SIZE,
            w: SIZE,
            h: SIZE,
        }
    }
}

struct Bullet {
    x: f32,
    y: f32,
    vx: f32,
}

struct Game {
    // player
    x: f32,
    y: f32,
    vy: f32,
    facing: f32,
    on_ground: bool,
    cooldown: f32,
    // input
    left: bool,
    right: bool,
    up: bool,
    down: bool,
    shoot: bool,
    // world
    cam: f32,
    last: Instant,
    obstacles: Vec<Obstacle>,
    enemies: Vec<Enemy>,
    bullets: Vec<Bullet>,
}

impl Game {
    fn new() -> Self {
        // (x, width, height) -- the player's jump apex is ~100px
        let obstacles = [
            (500.0, 40.0, 50.0),
            (800.0, 60.0, 70.0),
            (1100.0, 40.0, 40.0),
            (1140.0, 40.0, 80.0),  // "stairs" with the one before
            (1500.0, 100.0, 60.0), // wide: land on it and walk across
            (1900.0, 40.0, 80.0),
            (2300.0, 40.0, 50.0),
            (2340.0, 40.0, 50.0),
            (2800.0, 120.0, 70.0),
            (3300.0, 40.0, 80.0),
        ]
        .iter()
        .map(|&(x, w, h)| Obstacle { x, w, h })
        .collect();

        // (start x, patrol min x, patrol max x)
        let enemies = [
            (900.0, 880.0, 1060.0),
            (1700.0, 1620.0, 1860.0),
            (2500.0, 2400.0, 2760.0),
        ]
        .iter()
        .map(|&(x, min, max)| Enemy {
            x,
            min,
            max,
            dir: -1.0,
            hp: ENEMY_HP,
        })
        .collect();

        Self {
            x: 100.0,
            y: 0.0,
            vy: 0.0,
            facing: 1.0,
            on_ground: false,
            cooldown: 0.0,
            left: false,
            right: false,
            up: false,
            down: false,
            shoot: false,
            cam: 0.0,
            last: Instant::now(),
            obstacles,
            enemies,
            bullets: Vec::new(),
        }
    }

    /// Restart the level but keep the keys that are currently held.
    fn reset(&mut self) {
        let (l, r, u, d, s) = (self.left, self.right, self.up, self.down, self.shoot);
        *self = Game::new();
        self.left = l;
        self.right = r;
        self.up = u;
        self.down = d;
        self.shoot = s;
    }

    fn update(&mut self, sw: f32, sh: f32) {
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f32().min(0.05);
        self.last = now;
        let gt = sh - GROUND_H; // y of the ground's top edge
        let ground_y = gt - SIZE;

        // ---- horizontal movement, then push out of obstacles ----
        let dir = self.right as i32 as f32 - self.left as i32 as f32;
        if dir != 0.0 {
            self.facing = dir;
        }
        self.x = (self.x + dir * SPEED * dt).clamp(0.0, LEVEL_W - SIZE);
        for o in &self.obstacles {
            let r = o.rect(gt);
            // 1px shorter so standing on top never counts as a side hit
            let pr = Rect {
                x: self.x,
                y: self.y,
                w: SIZE,
                h: SIZE - 1.0,
            };
            if overlap(&pr, &r) {
                if dir > 0.0 {
                    self.x = r.x - SIZE;
                } else if dir < 0.0 {
                    self.x = r.x + r.w;
                }
            }
        }

        // ---- vertical movement, then land on / bump into obstacles ----
        if self.up && self.on_ground {
            self.vy = JUMP;
        }
        if self.down && !self.on_ground {
            self.vy += GRAVITY * 2.0 * dt; // fast-fall
        }
        self.vy += GRAVITY * dt;
        self.y += self.vy * dt;
        self.on_ground = false;
        if self.y >= ground_y {
            self.y = ground_y;
            self.vy = 0.0;
            self.on_ground = true;
        }
        for o in &self.obstacles {
            let r = o.rect(gt);
            // 1px narrower on each side so wall-sliding never snaps you on top
            let pr = Rect {
                x: self.x + 1.0,
                y: self.y,
                w: SIZE - 2.0,
                h: SIZE,
            };
            if overlap(&pr, &r) {
                if self.vy > 0.0 {
                    self.y = r.y - SIZE;
                    self.vy = 0.0;
                    self.on_ground = true;
                } else if self.vy < 0.0 {
                    self.y = r.y + r.h; // bonk head
                    self.vy = 0.0;
                }
            }
        }

        // ---- shooting (hold Space) ----
        self.cooldown -= dt;
        if self.shoot && self.cooldown <= 0.0 {
            let bx = if self.facing > 0.0 {
                self.x + SIZE
            } else {
                self.x - BULLET_W
            };
            self.bullets.push(Bullet {
                x: bx,
                y: self.y + SIZE / 2.0 - BULLET_H / 2.0,
                vx: self.facing * BULLET_SPEED,
            });
            self.cooldown = 0.25;
        }

        // ---- bullets: move, die on walls, damage enemies ----
        let mut bullets = std::mem::take(&mut self.bullets);
        bullets.retain_mut(|b| {
            b.x += b.vx * dt;
            if b.x < 0.0 || b.x > LEVEL_W {
                return false;
            }
            let br = Rect {
                x: b.x,
                y: b.y,
                w: BULLET_W,
                h: BULLET_H,
            };
            if self.obstacles.iter().any(|o| overlap(&br, &o.rect(gt))) {
                return false;
            }
            for e in self.enemies.iter_mut() {
                if overlap(&br, &e.rect(gt)) {
                    e.hp -= 1;
                    return false;
                }
            }
            true
        });
        self.bullets = bullets;
        self.enemies.retain(|e| e.hp > 0);

        // ---- enemies patrol; touching one restarts the level ----
        for e in &mut self.enemies {
            e.x += e.dir * ENEMY_SPEED * dt;
            if e.x < e.min {
                e.x = e.min;
                e.dir = 1.0;
            }
            if e.x > e.max {
                e.x = e.max;
                e.dir = -1.0;
            }
        }
        let pr = Rect {
            x: self.x,
            y: self.y,
            w: SIZE,
            h: SIZE,
        };
        if self.enemies.iter().any(|e| overlap(&pr, &e.rect(gt))) {
            self.reset();
            return;
        }

        // ---- camera follows the player, clamped to the level ----
        self.cam = (self.x + SIZE / 2.0 - sw * 0.4).clamp(0.0, (LEVEL_W - sw).max(0.0));
    }

    /// Everything to draw this frame, in screen coordinates.
    fn render(&self, sw: f32, sh: f32) -> Vec<Quad> {
        let gt = sh - GROUND_H;
        let cam = self.cam;
        let mut q: Vec<Quad> = Vec::new();

        // clouds: scroll at 30% of camera speed (parallax), wrapping around
        for i in 0..6 {
            let wx = i as f32 * 220.0 + 50.0;
            let sx = (wx - cam * 0.3).rem_euclid(sw + 200.0) - 100.0;
            q.push((
                [sx, 50.0 + (i % 3) as f32 * 45.0, 90.0, 28.0],
                [0.95, 0.97, 1.0, 1.0],
            ));
        }

        // ground, plus stripes that make the scrolling visible
        q.push(([0.0, gt, sw, GROUND_H], [0.0, 0.39, 0.0, 1.0]));
        let first = (cam / 80.0).floor() as i32;
        for k in first..first + (sw / 80.0) as i32 + 2 {
            q.push((
                [k as f32 * 80.0 - cam, gt, 8.0, GROUND_H],
                [0.0, 0.3, 0.0, 1.0],
            ));
        }

        for o in &self.obstacles {
            let r = o.rect(gt);
            q.push(([r.x - cam, r.y, r.w, r.h], [0.45, 0.3, 0.15, 1.0]));
        }

        for e in &self.enemies {
            let r = e.rect(gt);
            q.push(([r.x - cam, r.y, r.w, r.h], [0.8, 0.1, 0.1, 1.0]));
            // health bar
            let bar = SIZE * e.hp as f32 / ENEMY_HP as f32;
            q.push(([r.x - cam, r.y - 10.0, bar, 5.0], [1.0, 0.9, 0.2, 1.0]));
        }

        for b in &self.bullets {
            q.push(([b.x - cam, b.y, BULLET_W, BULLET_H], [1.0, 1.0, 0.3, 1.0]));
        }

        // player + an "eye" showing which way it faces
        q.push(([self.x - cam, self.y, SIZE, SIZE], [1.0, 0.65, 0.0, 1.0]));
        let eye_x = if self.facing > 0.0 {
            self.x + SIZE - 14.0
        } else {
            self.x + 6.0
        };
        q.push(([eye_x - cam, self.y + 8.0, 8.0, 8.0], [1.0, 1.0, 1.0, 1.0]));

        q
    }
}

// ======================= winit 0.30 app =======================

struct App {
    window: Option<Window>,
    gfx: Option<Gfx>,
    game: Game,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        event_loop.set_control_flow(ControlFlow::Poll);
        let window = event_loop
            .create_window(
                Window::default_attributes()
                    .with_title("ash sprite  (arrows: move/jump, space: shoot, F11: fullscreen)")
                    .with_inner_size(PhysicalSize::new(800, 600))
                    .with_resizable(true),
            )
            .unwrap();
        self.gfx = Some(Gfx::new(&window));
        self.window = Some(window);
        self.game.last = Instant::now();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                match event.physical_key {
                    PhysicalKey::Code(KeyCode::ArrowLeft) => self.game.left = pressed,
                    PhysicalKey::Code(KeyCode::ArrowRight) => self.game.right = pressed,
                    PhysicalKey::Code(KeyCode::ArrowUp) => self.game.up = pressed,
                    PhysicalKey::Code(KeyCode::ArrowDown) => self.game.down = pressed,
                    PhysicalKey::Code(KeyCode::Space) => self.game.shoot = pressed,
                    PhysicalKey::Code(KeyCode::F11) if pressed && !event.repeat => {
                        if let Some(w) = &self.window {
                            w.set_fullscreen(match w.fullscreen() {
                                Some(_) => None,
                                None => Some(Fullscreen::Borderless(None)),
                            });
                        }
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                let (Some(window), Some(gfx)) = (&self.window, &mut self.gfx) else {
                    return;
                };
                let size = window.inner_size();
                if size.width == 0 || size.height == 0 {
                    return; // minimized
                }
                if gfx.dirty || gfx.built_for != (size.width, size.height) {
                    gfx.build_swapchain(size);
                    if gfx.dirty {
                        return;
                    }
                }
                self.game.update(gfx.sw, gfx.sh);
                gfx.dirty = gfx.draw(&self.game.render(gfx.sw, gfx.sh));
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw(); // continuous rendering
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(gfx) = &self.gfx {
            unsafe { gfx.device.device_wait_idle().unwrap() };
        }
    }
}

fn main() {
    let event_loop = EventLoop::new().unwrap();
    let mut app = App {
        window: None,
        gfx: None,
        game: Game::new(),
    };
    event_loop.run_app(&mut app).unwrap();
}
